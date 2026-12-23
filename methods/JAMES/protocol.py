"""Pin the external J-List and prevent the detector from scoring its fit pool."""

import hashlib
import json
from pathlib import Path

import numpy as np

# JSON is a YAML subset. Loading this file has no dependency on PyTorch or JAMES.
CONFIG = json.loads(Path(__file__).with_name("config.yaml").read_text(encoding="utf-8"))
JLIST_IDS = frozenset(CONFIG["jlist_image_ids"])
if len(JLIST_IDS) != 100:
    raise ValueError("Expected the 100 official J-List image IDs")


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_package_and_weights(package, weights):
    for folder, keys in ((package, "upstream_sha256"), (weights, "weights_sha256")):
        for name, expected in CONFIG[keys].items():
            path = Path(folder) / name
            if not path.is_file() or file_sha(path) != expected:
                raise ValueError(
                    f"Missing or unexpected JAMES file: {path}. See methods/JAMES/README.md"
                )
    protocol = json.loads((Path(package) / "data/coco_protocol.json").read_text(encoding="utf-8"))
    if [int(x["image_id"]) for x in protocol["jlist_images"]] != CONFIG["jlist_image_ids"]:
        raise ValueError("Local pool differs from the official J-List pool")


def validate_rows(frame):
    if not frame.row_id.is_unique or not frame.occurrence.eq(1).all():
        raise ValueError("Expected unique row IDs and first occurrences only")
    if frame.duplicated(["image_id", "category"]).any():
        raise ValueError("Expected one mention per image and category")
    if not frame.split.isin(["train", "test"]).all():
        raise ValueError("Unknown data split")
    train_ids = set(frame.loc[frame.split.eq("train"), "image_id"])
    test_ids = set(frame.loc[frame.split.eq("test"), "image_id"])
    if test_ids & train_ids:
        raise ValueError("Training and test images overlap")
    if test_ids & JLIST_IDS:
        raise ValueError("Test data intersects the official J-List pool")


def validate_features(hidden, lens, n):
    for array, key, dtype in (
        (hidden, "hidden_width", np.float16),
        (lens, "lens_width", np.float64),
    ):
        if array.shape != (n, CONFIG[key]) or array.dtype != dtype or not np.isfinite(array).all():
            raise ValueError(
                f"Expected finite {key} array of shape {(n, CONFIG[key])} and dtype {dtype}"
            )
