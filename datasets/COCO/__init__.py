"""COCO val2014, fixed LLaVA-1.5-7B first-mention protocol."""

import csv
import hashlib
import json
from pathlib import Path

BASE = Path(__file__).resolve().parent
SPLITS = BASE / "splits"
REFERENCE = BASE / "reference"
COLUMNS = (
    "row_id",
    "image_id",
    "position",
    "n_tokens",
    "occurrence",
    "token_id",
    "category",
    "word",
    "hallucinated",
    "split",
)


def split_ids(split):
    if split not in ("train", "test", "excluded"):
        raise ValueError(f"Unknown COCO split {split}")
    return json.loads((SPLITS / f"{split}.json").read_text(encoding="utf-8"))


def manifest():
    """Insertion order equals the original LLaVA replay order."""
    with (SPLITS / "images.csv").open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    seen = set()
    train, test, excluded = [split_ids(s) for s in ("train", "test", "excluded")]
    if (len(train), len(test), set(excluded)) != (2500, 2498, {2299, 3553}):
        raise ValueError("Unexpected split sizes or exclusion IDs")
    split_for = {i: "train" for i in train}
    split_for.update({i: "test" for i in test})
    if len(split_for) != 4998 or len(rows) != 4998 or split_for.keys() & set(excluded):
        raise ValueError("Invalid COCO split or overlap")
    by_id = {}
    for row in rows:
        i = int(row["image_id"])
        if i in by_id or row["split"] != split_for.get(i) or row["sha256"] in seen:
            raise ValueError(f"COCO image {i} has an inconsistent split or duplicate image")
        if row["file"] != f"val2014/COCO_val2014_{i:012d}.jpg":
            raise ValueError(f"Invalid COCO file name for {i}")
        by_id[i] = dict(row, image_id=i, fold=int(row["fold"]))
        seen.add(row["sha256"])
    return by_id


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def image_path(data_root, row):
    path = Path(data_root) / row["file"]
    if sha256(path) != row["sha256"]:
        raise ValueError(f"COCO image bytes differ from the reference: {path.name}")
    return path
