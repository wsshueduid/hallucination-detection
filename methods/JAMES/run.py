"""Public entry points. Feature extraction imports the model dependencies lazily."""

from pathlib import Path

import numpy as np

from .evaluate import predict as score
from .protocol import validate_features, validate_rows
from .train import fit


def extract(frame, captions, model_path, data_root, device, jlist_path, cache_dir):
    from .extract import extract_features

    return extract_features(frame, captions, model_path, data_root, device, jlist_path, cache_dir)


def predict(frame, features, out, device, seeds):
    """Evaluate a refitted checkpoint on cached test features, with no labels."""
    validate_rows(frame)
    test = frame.split.eq("test").to_numpy(dtype=bool)
    if not test.any():
        raise ValueError("No test rows to score")
    hidden, lens = features["james_hidden"], features["james_lens"]
    validate_features(hidden, lens, len(frame))
    return score(Path(out) / "fitted.npz", hidden[test], lens[test])[:, None]


def run(frame, features, out, device, seeds):
    """JAMES has one deterministic fit on CPU, regardless of the neural probe seeds."""
    validate_rows(frame)
    if not frame.row_id.is_monotonic_increasing:
        raise ValueError("Sort rows by the original row_id before fitting JAMES")
    hidden, lens = features["james_hidden"], features["james_lens"]
    validate_features(hidden, lens, len(frame))
    train = frame.split.eq("train").to_numpy(dtype=bool)
    if not train.any() or train.all():
        raise ValueError("Both training and test rows are required")
    labels = frame.loc[train, "hallucinated"].to_numpy()
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("Invalid training labels")
    image_ids = frame.loc[train, "image_id"].to_numpy(dtype=np.int64)
    fit(hidden[train], lens[train], 1 - labels.astype(int), image_ids, out)
    return predict(frame, features, out, device, seeds)
