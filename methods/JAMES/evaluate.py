"""Read the six fitted arrays and compute the project's negative-grounding score."""

from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .protocol import CONFIG, validate_features


def predict(checkpoint, hidden, lens):
    """One score per row, in [-1, 0]. Requires only precomputed JAMES features."""
    validate_features(hidden, lens, len(hidden))
    rank = CONFIG["pca_dim"]
    width = rank + CONFIG["lens_width"]
    shapes = {
        "pca_mean": (CONFIG["hidden_width"],),
        "pca_components": (rank, CONFIG["hidden_width"]),
        "scaler_mean": (width,),
        "scaler_scale": (width,),
        "coef": (width,),
        "intercept": (),
    }
    with np.load(Path(checkpoint), allow_pickle=False) as archive:
        params = {k: archive[k] for k in shapes}
    for k, shape in shapes.items():
        if params[k].shape != shape or not np.isfinite(params[k]).all():
            raise ValueError(f"Unexpected shape or value in {k}")
    if (params["scaler_scale"] <= 0).any():
        raise ValueError("Nonpositive standardization scale")

    # Match sklearn's transform order so rounding agrees with the recorded classifier.
    with threadpool_limits(limits=CONFIG["blas_threads"]):
        basis = params["pca_components"].T
        projection = hidden.astype(basis.dtype) @ basis
        projection -= params["pca_mean"][None, :] @ basis
        design = np.concatenate([projection, lens], axis=1)
        standardized = (design - params["scaler_mean"]) / params["scaler_scale"]
        logits = standardized @ params["coef"] + params["intercept"]
        return -1.0 / (1.0 + np.exp(-logits))
