"""Replay the common captions through the upstream JAMES feature API."""

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, __version__ as pillow_version

from common.protocol import COCO, identity, read_json, sha, write_json

from .protocol import CONFIG, validate_features, validate_rows, verify_package_and_weights


def make_mentions(group, tokens, mention_class):
    """Map 1-based answer positions to the first subtoken accepted by JAMES."""
    mentions = []
    for row in group.itertuples(index=False):
        k = int(row.position) - 1
        n = int(row.n_tokens)
        if k < 0 or n < 1 or k + n > len(tokens) or tokens[k] != int(row.token_id):
            raise ValueError(f"Wrong token span at row {row.row_id}")
        # Follow the archived adapter for multi-word names (e.g. 'stop sign').
        word = str(row.word).lower().split()[0]
        mentions.append(mention_class(word, int(row.token_id), k))
    return mentions


def _load_pipeline(james, model_dir, device, jlist_dir, prompt):
    model = james.load_vlm(str(model_dir), device=str(device))
    model._vlm.eval()
    jlist = james.JList.from_pretrained(jlist_dir, device="cpu")
    # The feature API consults the official classifier's maps and layer choice.
    # Its learned PCA, scaler and logistic coefficients never score a row here.
    meta = james.James.load(jlist_dir)
    layout = (meta.n_layers, meta.hid_layer, meta.q, meta.n_features)
    if layout != (32, CONFIG["hidden_layer"], CONFIG["pca_dim"], 255) or jlist.n_prompts != 100:
        raise ValueError("Expected the released LLaVA-1.5-7B checkpoint")
    pipe = james.JamesPipeline(model, jlist, meta, paper_attention=True)
    if any(pipe._attn.get(stage) != "sdpa" for stage in ("readout", "hidden")):
        raise ValueError("The LLaVA JAMES adapter requires SDPA for both passes")
    pipe.prompt = prompt
    return pipe


def _cache_namespace(model_dir, device, frame, captions, torch, transformers):
    """Changing the input, the model or the execution environment starts fresh blocks."""
    model_hashes = {
        p.name: sha(p)
        for p in sorted(model_dir.iterdir())
        if p.is_file() and p.suffix in (".safetensors", ".bin", ".json", ".model", ".jinja", ".txt")
    }
    if not model_hashes:
        raise FileNotFoundError(f"No local LLaVA model in {model_dir}")
    info = dict(
        version=1,
        config=CONFIG,
        adapter_sha=sha(__file__),
        model=model_hashes,
        prompt=captions["prompt"],
        inputs=identity(frame, captions),
        image_manifest=sha(COCO / "splits" / "images.csv"),
        device=str(device),
        torch=str(torch.__version__),
        transformers=transformers.__version__,
        numpy=np.__version__,
        pillow=pillow_version,
    )
    if torch.device(device).type == "cuda":
        info["gpu"] = torch.cuda.get_device_name(device)
        info["cuda"] = torch.version.cuda
    name = hashlib.sha256(json.dumps(info, sort_keys=True).encode()).hexdigest()
    return name, info


def _load_block(path, ids):
    if not path.is_file() or not path.with_suffix(".json").is_file():
        return None
    if read_json(path.with_suffix(".json"))["sha256"] != sha(path):
        raise ValueError(f"Damaged JAMES replay block {path}")
    with np.load(path, allow_pickle=False) as z:
        if not np.array_equal(z["row_id"], ids):
            raise ValueError(f"Unexpected row order in {path}")
        pair = z["hidden"], z["lens"]
    validate_features(*pair, len(ids))
    return pair


def _save_block(path, ids, hidden, lens):
    validate_features(hidden, lens, len(ids))
    tmp = path.with_suffix(".part.npz")
    np.savez(tmp, row_id=ids, hidden=hidden, lens=lens)
    tmp.replace(path)
    write_json(path.with_suffix(".json"), {"sha256": sha(path)})


def extract_features(frame, captions, model_path, data_root, device, jlist_path, cache_dir):
    """Get FP16 hidden and FP64 visual features in the same order as frame."""
    validate_rows(frame)
    if jlist_path is None or not Path(jlist_path).is_dir():
        raise FileNotFoundError("Point --jlist-path to the downloaded JAMES-LLaVA-1.5-7b directory")
    model_dir, jlist_dir = Path(model_path).resolve(), Path(jlist_path).resolve()
    if not model_dir.is_dir():
        raise FileNotFoundError(model_dir)
    try:
        import james
        import torch
        import transformers
    except ImportError as exc:
        raise ImportError(
            "Install the JAMES extraction dependencies in methods/JAMES/README.md"
        ) from exc
    verify_package_and_weights(Path(james.__file__).parent, jlist_dir)
    namespace, provenance = _cache_namespace(
        model_dir, device, frame, captions, torch, transformers
    )
    cache = Path(cache_dir) / namespace
    cache.mkdir(parents=True, exist_ok=True)
    write_json(cache / "inputs.json", provenance)

    seqs = {r["image_id"]: r["tokens"] for r in captions["records"]}
    if len(seqs) != len(captions["records"]) or not set(frame.image_id).issubset(seqs):
        raise ValueError("Duplicate or missing caption IDs")
    hidden = np.empty((len(frame), CONFIG["hidden_width"]), dtype=np.float16)
    lens = np.empty((len(frame), CONFIG["lens_width"]), dtype=np.float64)
    groups = frame.groupby("image_id", sort=False).indices
    images = list(groups)
    pipe = None
    with torch.no_grad():
        for start in range(0, len(images), 40):
            chunk = images[start : start + 40]
            ix = np.concatenate([groups[i] for i in chunk])
            row_ids = frame.iloc[ix].row_id.to_numpy(dtype=np.int64)
            path = cache / f"block_{start:04d}.npz"
            saved = _load_block(path, row_ids)
            if saved is None:
                for i in chunk:
                    rows = groups[i]
                    tokens = seqs[i]
                    mentions = make_mentions(frame.iloc[rows], tokens, james.Mention)
                    image_path = Path(data_root) / "val2014" / f"COCO_val2014_{i:012d}.jpg"
                    with Image.open(image_path) as f:
                        image = f.convert("RGB")
                    if pipe is None:
                        pipe = _load_pipeline(
                            james, model_dir, device, jlist_dir, captions["prompt"]
                        )
                        prefix = pipe.model.processor_inputs(image, pipe.prompt)[0][0].tolist()
                        if prefix != captions["prefix"] or prefix.count(32000) != 576:
                            raise ValueError("JAMES prompt IDs differ from the archived prefix")
                    h, v, _ = pipe.features(image, tokens, mentions)
                    hidden[rows], lens[rows] = h, v
                _save_block(path, row_ids, hidden[ix], lens[ix])
            else:
                hidden[ix], lens[ix] = saved
            print(f"JAMES replay {start + len(chunk)}/{len(images)} images", flush=True)
    return {"james_hidden": hidden, "james_lens": lens}
