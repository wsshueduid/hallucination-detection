"""Estimate a fixed hallucination risk for each COCO category on training mentions."""

from pathlib import Path

from common.protocol import read_json, write_json


def fit(train):
    """Use first mentions only. Count each image once per category."""
    if train.empty or not train.split.eq("train").all():
        raise ValueError("Expected only training rows")
    if not train.occurrence.eq(1).all() or train.duplicated(["image_id", "category"]).any():
        raise ValueError("Expected one first mention per image and category")
    if (
        not train.hallucinated.isin([0, 1]).all()
        or train.category.isna().any()
        or train.category.eq("").any()
    ):
        raise ValueError("Invalid training label or category")
    counts = train.groupby("category").hallucinated.agg(["sum", "size"])
    return {
        "train_mentions": len(train),
        "train_hallucinations": int(train.hallucinated.sum()),
        "fallback": float(train.hallucinated.mean()),
        "rates": (counts["sum"] / counts["size"]).to_dict(),
    }


def predict(frame, features, out, device, seeds):
    """Look up one risk per test mention, preserving input order."""
    table = read_json(Path(out) / "rates.json")
    categories = frame.loc[frame.split.eq("test"), "category"]
    if categories.empty or categories.isna().any() or categories.eq("").any():
        raise ValueError("Expected nonempty test categories")
    return categories.map(table["rates"]).fillna(table["fallback"]).to_numpy(float)[:, None]


def run(frame, features, out, device, seeds):
    """Fit a single table independently of the neural probe seeds."""
    if Path(out).resolve() == Path(__file__).resolve().with_name("reference"):
        raise ValueError("Keep the reference rates separate from training outputs")
    train = frame.loc[frame.split.eq("train")]
    if frame.loc[frame.split.eq("test"), "image_id"].isin(train.image_id).any():
        raise ValueError("Image overlap across training and test splits")
    write_json(Path(out) / "rates.json", fit(train))
    return predict(frame, features, out, device, seeds)
