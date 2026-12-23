"""Fit on training mentions only. Preserve the reference randomized SVD rank."""

import numpy as np
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

from .._probes import configuration, save_arrays

CFG = configuration(__file__)


def fit_projection(raw_train, path):
    rank = CFG["svd_fit_rank"]
    if min(raw_train.shape) < rank or rank < 128:
        raise ValueError(f"Expected at least {rank} examples and a PCA fit rank of at least 128")
    with threadpool_limits(limits=3):
        pca = PCA(
            n_components=rank, svd_solver="randomized", random_state=CFG["svd_seed"], whiten=False
        )
        pca.fit(raw_train)
    save_arrays(
        path,
        mean=pca.mean_,
        components=pca.components_[:128],
        ratios=pca.explained_variance_ratio_[:128],
    )


def project(raw, path):
    with np.load(path, allow_pickle=False) as arrays:
        mean, components = arrays["mean"], arrays["components"]
    if mean.shape != (4096,) or components.shape != (128, 4096):
        raise ValueError("ONP expects a 4096 to 128 PCA map")
    # Reproduce the historical order of float32 operations in two 64-D blocks.
    with threadpool_limits(limits=3):
        z = np.column_stack([raw @ c.T - mean @ c.T for c in np.split(components, 2)])
    if not np.isfinite(z).all():
        raise ValueError("Non-finite PCA projection")
    return z
