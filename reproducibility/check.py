"""Inspect immutable inputs and optionally validate a local LLaVA checkpoint."""

import argparse
import importlib.metadata
import platform
import sys
from pathlib import Path

import numpy as np

from common.protocol import (
    ROOT,
    COCO,
    CAPTIONS,
    REF,
    rows,
    read_captions,
    check_images,
    read_json,
    splits,
    sha,
    identity,
    write_json,
)


def environment(device="cpu"):
    data = dict(
        python=sys.version.split()[0],
        system=platform.system(),
        machine=platform.machine(),
        device=str(device),
        packages={},
    )
    for pkg in (
        "numpy",
        "pandas",
        "scipy",
        "scikit-learn",
        "torch",
        "torchvision",
        "transformers",
        "tokenizers",
        "safetensors",
        "nltk",
        "ijson",
        "Pillow",
        "james",
        "threadpoolctl",
    ):
        try:
            data["packages"][pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            pass
    if str(device).startswith("cuda"):
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("No visible CUDA device")
        data.update(
            gpu=torch.cuda.get_device_name(device),
            cuda=torch.version.cuda,
            cudnn=torch.backends.cudnn.version(),
            capability=torch.cuda.get_device_capability(device),
            tf32=torch.backends.cuda.matmul.allow_tf32,
        )
    return data


def model_check(folder):
    expected = read_json(REF / "model_files.json")["sha256"]
    mismatches = []
    for name, digest in expected.items():
        p = folder / name
        if not p.is_file() or sha(p) != digest:
            mismatches.append(name)
    return mismatches


def check():
    checks = read_json(REF / "checksums.json")
    for k, v in checks.items():
        if sha(ROOT / k) != v:
            raise ValueError("Reference file differs: " + k)
    d = rows()
    cap = read_captions(CAPTIONS, d)
    tr, te = splits()
    jlist = set(read_json(ROOT / "methods" / "JAMES" / "config.yaml")["jlist_image_ids"])
    if len(jlist) != 100 or jlist & set(te) or len(jlist & set(tr)) != 7:
        raise ValueError("Unexpected J-List pool or test overlap")
    for side, target in (("train", (8496, 2490, 2214)), ("test", (8454, 2486, 2175))):
        x = d[d.split.eq(side)]
        if (len(x), x.image_id.nunique(), x.hallucinated.sum()) != target:
            raise ValueError("Unexpected counts for " + side)
    check_images(None)
    print(
        "Reference checksums OK. 4998 images, 16950 first mentions, no test overlap with train or J-List."
    )
    return identity(d, cap)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cpu")
    p.add_argument("--data-root", type=Path)
    p.add_argument("--model-path", type=Path)
    p.add_argument("--output", type=Path, default=Path("outputs/environment.json"))
    a = p.parse_args()
    meta = environment(a.device)
    meta["identity"] = check()
    if a.data_root:
        print("Verified images", check_images(a.data_root))
    if a.model_path:
        meta["model_files_different"] = model_check(a.model_path)
    write_json(a.output, meta)
    print(meta)
    if meta.get("model_files_different"):
        raise SystemExit("Model files differ from the reference. See the environment report.")


if __name__ == "__main__":
    main()
