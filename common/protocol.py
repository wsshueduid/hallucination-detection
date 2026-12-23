"""One public COCO split and caption-relative indexing contract for every detector."""

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
COCO = ROOT / "datasets" / "COCO"
REF = ROOT / "reproducibility" / "reference"
CAPTIONS = COCO / "reference" / "captions.json.gz"
MENTIONS = COCO / "reference" / "mentions.csv"
SEEDS = (42, 1042, 2042)
METHODS = (
    "TokenPosition",
    "ObjectCategory",
    "SVAR",
    "PAS",
    "T-VHD",
    "VIB-Probe",
    "HaloProbe",
    "IC",
    "GLSim",
    "VisER",
    "JAMES",
    "ONP",
)
MULTI = ("ONP", "VIB-Probe", "HaloProbe")
# No truth bit is part of the inference input.
KEYS = [
    "row_id",
    "image_id",
    "position",
    "n_tokens",
    "token_id",
    "word",
    "category",
    "occurrence",
    "split",
]


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_json(path):
    path = Path(path)
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    tmp.replace(path)


def splits():
    tr, te, ex = [read_json(COCO / "splits" / (s + ".json")) for s in ("train", "test", "excluded")]
    if (len(tr), len(te), len(set(tr + te)), set(ex)) != (2500, 2498, 4998, {2299, 3553}) or set(
        ex
    ) & set(tr + te):
        raise ValueError("Invalid COCO split or image overlap")
    return tr, te


def read_frame(path):
    return pd.read_csv(path, keep_default_na=False, float_precision="round_trip")


def rows(path=MENTIONS):
    d = read_frame(path)
    tr, te = splits()
    if not set(KEYS + ["hallucinated"]) <= set(d):
        raise ValueError("Missing mention columns")
    for c in (
        "row_id",
        "image_id",
        "position",
        "n_tokens",
        "token_id",
        "occurrence",
        "hallucinated",
    ):
        if not pd.api.types.is_integer_dtype(d[c]):
            raise ValueError("Expected integer " + c)
    if not (
        d.row_id.is_unique
        and d.row_id.is_monotonic_increasing
        and d.position.ge(1).all()
        and d.n_tokens.ge(1).all()
        and (d.position + d.n_tokens - 1).le(512).all()
        and d.occurrence.eq(1).all()
        and not d.duplicated(["image_id", "category"]).any()
        and set(d.hallucinated) == {0, 1}
        and set(d.split) == {"train", "test"}
        and d.category.ne("").all()
        and d.word.ne("").all()
    ):
        raise ValueError("Invalid mention identity, boundary, class, label or order")
    for side, ids in (("train", tr), ("test", te)):
        if not d.split.eq(side).equals(d.image_id.isin(ids)):
            raise ValueError("Split conflict in " + side)
    return d


def read_captions(path, d):
    captions = read_json(path)
    prefix = captions["prefix"]
    if (
        len(prefix) != 625
        or prefix.count(32000) != 576
        or "Please describe this image in detail." not in captions["prompt"]
    ):
        raise ValueError("Unexpected prompt or visual token range")
    start = prefix.index(32000)
    if prefix[start : start + 576] != [32000] * 576:
        raise ValueError("The image tokens must be contiguous")
    records = captions["records"]
    seqs = {r["image_id"]: r["tokens"] for r in records}
    tr, te = splits()
    if set(seqs) != set(tr + te) or len(records) != len(seqs):
        raise ValueError("Caption IDs do not match COCO protocol")
    for seq in seqs.values():
        if len(seq) > 512 or any(not isinstance(t, int) or t < 0 or t == 32000 for t in seq):
            raise ValueError("Invalid answer token sequence")
    for r in d.itertuples():
        seq = seqs[r.image_id]
        a = r.position - 1
        if a + r.n_tokens > len(seq) or seq[a] != r.token_id:
            raise ValueError(f"Token mismatch at row {r.row_id}")
    return captions


def identity(d, captions):
    """Bind the cache to ordered non-label metadata and the exact token stream."""
    h = hashlib.sha256(d[KEYS].to_csv(index=False, lineterminator="\n").encode())
    h.update(np.asarray(captions["prefix"], dtype="<i8").tobytes())
    for rec in sorted(captions["records"], key=lambda v: v["image_id"]):
        seq = rec["tokens"]
        h.update(np.asarray([rec["image_id"], len(seq), *seq], dtype="<i8").tobytes())
    return h.hexdigest()


def check_images(data_root, selected=None):
    manifest = read_frame(COCO / "splits" / "images.csv")
    tr, te = splits()
    if len(manifest) != len(tr + te) or set(manifest.image_id) != set(tr + te):
        raise ValueError("Image inventory mismatch")
    if set(manifest[manifest.split.eq("train")].sha256) & set(
        manifest[manifest.split.eq("test")].sha256
    ):
        raise ValueError("Repeated image content across splits")
    for r in manifest.itertuples():
        if r.image_id not in (tr if r.split == "train" else te):
            raise ValueError("Image manifest split mismatch")
        if data_root is not None and (selected is None or r.image_id in selected):
            path = Path(data_root) / "val2014" / f"COCO_val2014_{r.image_id:012d}.jpg"
            if sha(path) != r.sha256:
                raise ValueError(f"Different image bytes for {r.image_id}")
    return len(manifest)
