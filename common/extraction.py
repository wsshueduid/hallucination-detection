"""LLaVA teacher-forced feature replay. This module never receives hallucination labels."""

import gc
import hashlib
from importlib import import_module
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import transformers

from common.cache import SPECS, commit, store
from common.protocol import ROOT, COCO, KEYS, identity, sha, write_json, read_json
from datasets.COCO import manifest, image_path
from models.llava_1_5 import load_model, read_image

EAGER = {"halo", "svar", "pas"}
SDPA = {"onp", "tvhd", "vib", "ic", "glsim", "viser"}


def detector(method):
    return import_module(f"methods.{method}.run")


def halo_features(attentions, q, left, logits):
    stats = []
    steps = torch.cat([q, q + 1])
    for a in attentions:
        top = a[0, :, :, left : left + 576].index_select(1, steps).topk(20, dim=-1).values.float()
        mass = top.sum(-1, keepdim=True)
        p = top / torch.where(mass == 0, torch.ones_like(mass), mass)
        h = -torch.special.xlogy(p, p).sum(-1)
        stats.append(torch.stack((top.mean(-1).T, h.T)))
    vis = (
        torch.stack(stats, dim=2)
        .view(2, 2, len(q), 32, 32)
        .permute(2, 0, 1, 3, 4)
        .reshape(len(q), 4096)
    )
    top = logits[0].index_select(0, q).float().topk(100, dim=-1).values
    p = top.softmax(-1)
    score = torch.stack((-torch.special.xlogy(p, p).sum(-1), top[:, 0], p[:, 0]), 1)
    return torch.cat((vis, score), 1).cpu().numpy()


def legacy_precision(x):
    # The original fixed baselines pass through a 12-significant-digit CSV.
    return np.char.mod("%.12g", x.astype(np.float64)).astype(np.float64)


class Replay:
    def __init__(self, model_path, device, captions, keys, backend):
        self.net, self.proc = load_model(model_path, device, backend)
        self.dev = device
        self.lm = self.net.model.language_model
        self.prefix = captions["prefix"]
        self.left = self.prefix.index(32000)
        self.keys = keys
        self.eager = backend == "eager"
        self.handles = []
        self.heads = []
        if keys & {"tvhd", "vib"}:
            for layer in self.lm.layers:
                self.handles.append(layer.self_attn.o_proj.register_forward_pre_hook(self.hook))

    def hook(self, module, args):
        self.heads.append(args[0][0].index_select(0, self.indices))

    def close(self):
        for h in self.handles:
            h.remove()
        self.heads.clear()

    @torch.inference_mode()
    def one(self, group, tokens, image):
        if "hallucinated" in group:
            raise ValueError("Do not pass labels to signal extraction")
        n = len(group)
        keys = self.keys
        start = len(self.prefix)
        x = torch.tensor([self.prefix + tokens], device=self.dev)
        q = x.new_tensor(group.position.to_numpy() + start - 2)
        tid = x[0, q + 1]
        end = q + x.new_tensor(group.n_tokens.to_numpy())
        if not np.array_equal(tid.tolist(), group.token_id) or int(end.max()) >= x.shape[1]:
            raise ValueError("Wrong target token offset")
        self.indices = torch.cat((q, end))
        self.heads.clear()
        pixels = self.proc.image_processor(images=image, return_tensors="pt").pixel_values.to(
            self.dev, dtype=torch.float16
        )
        out = self.net.model(
            input_ids=x,
            attention_mask=torch.ones_like(x),
            pixel_values=pixels,
            output_attentions=self.eager,
            output_hidden_states=not self.eager,
            return_dict=True,
            use_cache=False,
        )
        result = {}
        left = self.left
        if self.eager:
            if len(out.attentions) != 32:
                raise RuntimeError("Eager text attention unavailable")
            if "pas" in keys:
                result["pas"] = detector("PAS").extract(out.attentions, q, start)
            if "svar" in keys:
                result["svar"] = detector("SVAR").extract(out.attentions, q, left)
            if "halo" in keys:
                logits = self.net.lm_head(out.last_hidden_state)
                result["halo"] = halo_features(out.attentions, q, left, logits)
            return result
        hs = out.hidden_states
        if len(hs) != 33:
            raise ValueError("Unexpected number of hidden states")
        if "onp" in keys:
            h = hs[16][0, start:].cpu().numpy()
            result["onp"] = np.stack(
                [
                    h[p - 1 : p - 1 + k].mean(0, dtype=np.float32)
                    for p, k in zip(group.position, group.n_tokens, strict=True)
                ]
            )
        if self.handles:
            if len(self.heads) != 32:
                raise RuntimeError("Missing attention-head outputs")
            heads = torch.stack(self.heads, 1)
            self.heads.clear()
            if "vib" in keys:
                result["vib"] = heads[n:].cpu().numpy()
            if "tvhd" in keys:
                self.indices = q - 576
                text = torch.cat((x[:, :left], x[:, left + 576 :]), 1)
                self.lm(input_ids=text, attention_mask=torch.ones_like(text), use_cache=False)
                dist = detector("T-VHD").extract(heads[:n], torch.stack(self.heads, 1))
                result["tvhd"] = legacy_precision(dist)
                self.heads.clear()
        if "ic" in keys:
            result["ic"] = legacy_precision(
                detector("IC").extract(self.net, self.proc.tokenizer, hs, left, group.word)
            )
        if keys & {"glsim", "viser"}:
            context = F.normalize(hs[31][0, start - 1], dim=-1)
            previous = F.normalize(hs[31][0, q], dim=-1)
            patches = hs[32][0, left : left + 576]
            logp = self.net.lm_head(patches).float().log_softmax(-1)
            prob = logp.softmax(-1).index_select(1, tid).T.contiguous()
            patches = F.normalize(patches, dim=-1)
            if "glsim" in keys:
                final = F.normalize(hs[32][0, q], dim=-1)
                result["glsim"] = legacy_precision(
                    detector("GLSim").extract(context, previous, final, patches, prob)
                )
            if "viser" in keys:
                result["viser"] = legacy_precision(
                    detector("VisER").extract(
                        context, previous, patches, prob, self.lm, x[0, start:], q + 1 - start
                    )
                )
        return result


def lineage(source, model_path, device):
    """Reject partial replay blocks from different inputs, code or hardware."""
    files = [Path(__file__), ROOT / "models" / "llava_1_5.py", ROOT / "common" / "cache.py"]
    files.extend(
        ROOT / "methods" / m / "run.py" for m in ("GLSim", "IC", "PAS", "T-VHD", "SVAR", "VisER")
    )
    return dict(
        source=source,
        device=torch.cuda.get_device_name(device),
        cuda=torch.version.cuda,
        torch=str(torch.__version__),
        transformers=transformers.__version__,
        numpy=np.__version__,
        files={
            p.name: sha(p)
            for p in sorted(model_path.iterdir())
            if p.suffix in (".json", ".model", ".safetensors", ".jinja")
        },
        code={str(p.relative_to(ROOT)): sha(p) for p in files},
        images=sha(COCO / "splits" / "images.csv"),
    )


def replay_group(frame, captions, model_path, data_root, device, folder, keys, backend, meta):
    """Restart by block. Completed matrices are exported in original row order."""
    meta = dict(meta, keys=sorted(keys), backend=backend, block_size=20)
    name = hashlib.sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()
    chunks = folder / "blocks" / name
    chunks.mkdir(parents=True, exist_ok=True)
    write_json(chunks / "run.json", meta)
    lookup = manifest()
    groups = list(frame.groupby("image_id", sort=False).indices.items())
    seq = {r["image_id"]: r["tokens"] for r in captions["records"]}
    maps = {
        k: np.lib.format.open_memmap(
            folder / (k + ".part.npy"),
            mode="w+",
            dtype=SPECS[k][1],
            shape=(len(frame), *SPECS[k][0]),
        )
        for k in keys
    }
    worker = None
    try:
        for off in range(0, len(groups), 20):
            block = groups[off : off + 20]
            ix = np.concatenate([a for i, a in block])
            ids = frame.row_id.to_numpy()[ix]
            file = chunks / f"{off:05d}.npz"
            side = file.with_suffix(".json")
            if not (file.is_file() and side.is_file() and sha(file) == read_json(side)["sha256"]):
                if worker is None:
                    worker = Replay(model_path, device, captions, keys, backend)
                data = [
                    worker.one(frame.iloc[a], seq[i], read_image(image_path(data_root, lookup[i])))
                    for i, a in block
                ]
                tmp = file.with_suffix(".part.npz")
                np.savez(tmp, row_id=ids, **{k: np.concatenate([s[k] for s in data]) for k in keys})
                tmp.replace(file)
                write_json(side, dict(sha256=sha(file)))
            with np.load(file, allow_pickle=False) as f:
                np.testing.assert_array_equal(f["row_id"], ids)
                for k in keys:
                    a = f[k]
                    if a.shape != (len(ix), *SPECS[k][0]) or not np.isfinite(a).all():
                        raise ValueError(f"Bad {k} in {file}")
                    maps[k][ix] = a
            print(backend, min(off + 20, len(groups)), "/", len(groups), flush=True)
    finally:
        if worker is not None:
            worker.close()
    for key in keys:
        maps.pop(key).flush()
        commit(folder, key, meta["source"], len(frame), meta)


def extract(frame, captions, model_path, data_root, device, folder, keys, jlist_path):
    if not keys:
        return
    if not torch.cuda.is_available() or torch.device(device).type != "cuda":
        raise ValueError("Use --device cuda or cuda:N for LLaVA replay")
    frame = frame[KEYS].copy()
    folder.mkdir(parents=True, exist_ok=True)
    source = identity(frame, captions)
    meta = lineage(source, model_path, device)
    for backend, bundle in (("sdpa", SDPA), ("eager", EAGER)):
        requested = set(keys) & bundle
        if requested:
            replay_group(
                frame, captions, model_path, data_root, device, folder, requested, backend, meta
            )
            gc.collect()
            torch.cuda.empty_cache()
    if "james_hidden" in keys:
        values = detector("JAMES").extract(
            frame, captions, model_path, data_root, device, jlist_path, folder / "james_blocks"
        )
        for k, v in values.items():
            store(folder, k, source, v, dict(meta, backend="upstream-james"))
