"""Regenerate LLaVA-1.5-7B COCO captions in the archived order, one image per call."""

import argparse
import gzip
import json
import os
from pathlib import Path

from datasets.COCO import REFERENCE, SPLITS, image_path, manifest, sha256


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    content = json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n"
    tmp.write_bytes(gzip.compress(content.encode("utf-8"), mtime=0))
    os.replace(tmp, path)


def generate_one(net, processor, image, template, device):
    import torch

    with torch.inference_mode():
        batch = processor(
            text=[template["prompt"]], images=[image], padding=True, return_tensors="pt"
        ).to(device, dtype=torch.float16)
        prefix = template["prefix"]
        if batch.input_ids[0].tolist() != prefix or not batch.attention_mask.all():
            raise ValueError("The processor did not reproduce the frozen 625-token input")
        output = net.generate(
            **batch, max_new_tokens=512, do_sample=False, num_beams=1, use_cache=True
        )
        tokens = output[0, len(prefix) :].tolist()
    while tokens and tokens[-1] == processor.tokenizer.pad_token_id:
        tokens.pop()
    if tokens and tokens[-1] == processor.tokenizer.eos_token_id:
        tokens.pop()
    if not tokens or len(tokens) > 512 or any(t in (2, 32000, 32001) for t in tokens):
        raise ValueError("Unexpected answer tokens")
    return tokens, processor.decode(tokens, skip_special_tokens=True)


def run(args):
    import torch
    import transformers
    from models.llava_1_5 import load_model, read_image

    destination = args.output
    if destination.suffix != ".gz" or destination.resolve().is_relative_to(REFERENCE.resolve()):
        raise ValueError("Provide a new .json.gz path outside the frozen reference directory")
    if destination.exists():
        raise FileExistsError(f"Choose a new --output. File already exists: {destination}")
    torch.manual_seed(42)
    images = manifest()
    template = json.loads((REFERENCE / "prompt.json").read_text(encoding="utf-8"))
    # Keep an explicit restart contract separate from the portable caption file.
    # A second run writes to a new path unless resuming the same unfinished job.
    step = 25
    progress = destination.with_name(destination.name + ".parts")
    metadata = {
        "images": sha256(SPLITS / "images.csv"),
        "template": sha256(REFERENCE / "prompt.json"),
        "script": sha256(__file__),
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "device": args.device,
        "device_name": (
            torch.cuda.get_device_name(args.device) if args.device.startswith("cuda") else "CPU"
        ),
        "model": {
            p.name: sha256(p)
            for p in sorted(args.model_path.iterdir())
            if p.suffix in {".json", ".safetensors", ".bin", ".model"}
        },
        "chunk_size": step,
    }
    net, processor = load_model(args.model_path, args.device)
    net.eval()
    records = []
    keys = list(images)
    for start in range(0, len(keys), step):
        chunk = keys[start : start + step]
        checkpoint = progress / f"{start:05d}.json.gz"
        if checkpoint.exists():
            with gzip.open(checkpoint, "rt", encoding="utf-8") as source:
                part = json.load(source)
            if part["metadata"] != metadata or [r["image_id"] for r in part["records"]] != chunk:
                raise ValueError("Restart settings differ. Choose a fresh output path.")
            records.extend(part["records"])
        else:
            rows = []
            for i in chunk:
                image = read_image(image_path(args.data_root, images[i]))
                tokens, caption = generate_one(net, processor, image, template, args.device)
                rows.append(dict(image_id=i, tokens=tokens, caption=caption))
            save(checkpoint, dict(metadata=metadata, records=rows))
            records.extend(rows)
        print(f"Captions {len(records)}/{len(keys)}", flush=True)
    save(destination, dict(template, records=records))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-path", type=Path, required=True)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--output", type=Path, default=Path("outputs/captions.json.gz"))
    run(p.parse_args())


if __name__ == "__main__":
    main()
