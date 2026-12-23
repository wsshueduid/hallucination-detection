"""Validation and data-only checkpoint I/O for the three PyTorch probes."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch


def configuration(source):
    """The checked-in YAML files use JSON syntax for dependency-free loading."""
    return json.loads(Path(source).with_name("config.yaml").read_text(encoding="utf-8"))


def split_indices(frame, features, name, shape, dtype, *, fitting):
    """Return row offsets without treating the archived row_id as a cache offset."""
    matrix = features[name]
    if matrix.dtype != dtype or matrix.shape != (len(frame), *shape):
        raise ValueError(f"{name} needs {dtype} features with shape {(len(frame), *shape)}")
    if not frame.split.isin(("train", "test")).all():
        raise ValueError("Each split must be train or test")
    if not frame.row_id.is_unique or not frame.occurrence.eq(1).all():
        raise ValueError("Use distinct rows with occurrence == 1")
    train = np.flatnonzero(frame.split.eq("train"))
    test = np.flatnonzero(frame.split.eq("test"))
    if not len(test) or (fitting and not len(train)):
        raise ValueError("Missing train or test samples")
    if set(frame.image_id.iloc[train]).intersection(frame.image_id.iloc[test]):
        raise ValueError("Training and test images overlap")
    if fitting:
        # Permutations in the source experiments index the ascending training rows.
        train = train[np.argsort(frame.row_id.to_numpy()[train])]
        if set(frame.hallucinated.iloc[train].unique()) != {0, 1}:
            raise ValueError("Expected both positive and negative training samples")
    return matrix, train, test


def standardize_stats(t):
    mean, sd = t.mean(0), t.std(0, unbiased=False)
    sd[sd < 1e-8] = 1
    return mean, sd


def training_cells(position, correct, width=20):
    """Construct the original 20-token strata for first mentions (1-based)."""
    bins = (np.asarray(position) - 1) // width
    cells = []
    for key in np.unique(bins):
        rows = np.flatnonzero(bins == key)
        pos, neg = rows[correct[rows] == 1], rows[correct[rows] == 0]
        if len(pos) and len(neg):
            cells.append((pos, neg))
    return cells


def save_arrays(path, **arrays):
    path = Path(path)
    staged = path.with_suffix(f".{os.getpid()}.tmp")
    try:
        with staged.open("wb") as f:
            np.savez(f, **arrays)
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


def save_head(directory, seed, net, log):
    path = Path(directory) / f"seed{seed}.npz"
    save_arrays(path, **{k: t.detach().cpu().numpy() for k, t in net.state_dict().items()})
    payload = dict(seed=int(seed), parameters=sum(p.numel() for p in net.parameters()), **log)
    path.with_suffix(".json").write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def load_head(directory, seed, net, device):
    path = Path(directory) / f"seed{seed}.npz"
    with np.load(path, allow_pickle=False) as arrays:
        state = {k: torch.from_numpy(arrays[k]) for k in arrays.files}
    net.load_state_dict(state, strict=True)
    return net.to(device).eval()


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array)).hexdigest()
