"""Refit JAMES on project training mentions. The visual features are already frozen."""

import json
from pathlib import Path

import numpy as np
import sklearn
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .protocol import CONFIG, file_sha, validate_features


def _classifier(c):
    return make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=CONFIG["max_iter"]))


def fit(hidden, lens, grounded, image_ids, out):
    """Only pass training rows. Select C by unweighted mean image-fold AUROC."""
    y, groups = np.asarray(grounded), np.asarray(image_ids)
    validate_features(hidden, lens, len(y))
    if y.ndim != 1 or groups.shape != y.shape or set(np.unique(y)) != {0, 1}:
        raise ValueError("Expected aligned binary labels and image IDs")
    if len(y) < CONFIG["pca_dim"] or len(np.unique(groups)) < CONFIG["folds"]:
        raise ValueError("Not enough training mentions or images for JAMES")
    with threadpool_limits(limits=CONFIG["blas_threads"]):
        # The upstream estimator fits PCA once on all training mentions before
        # the grouped C search. A separate scaler is fitted within each fold.
        h = hidden.astype(np.float32)
        pca = PCA(n_components=CONFIG["pca_dim"], random_state=CONFIG["pca_random_state"]).fit(h)
        data = np.concatenate([pca.transform(h), lens], axis=1)
        folds = list(GroupKFold(CONFIG["folds"]).split(data, y, groups))
        means = {}
        for c in CONFIG["C_grid"]:
            aucs = []
            for tr, va in folds:
                clf = _classifier(c).fit(data[tr], y[tr])
                if len(np.unique(y[va])) == 2:
                    aucs.append(roc_auc_score(y[va], clf.predict_proba(data[va])[:, 1]))
            if not aucs:
                raise ValueError("No validation folds contain both labels")
            means[c] = float(np.mean(aucs))
        best = max(means, key=means.get)  # keep the first grid entry on exact ties
        classifier = _classifier(best).fit(data, y)
        scaler, lr = classifier[0], classifier[1]

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "fitted.npz"
    tmp = path.with_suffix(".tmp.npz")
    # James.__post_init__ makes the basis C-contiguous before inference and save.
    np.savez(
        tmp,
        pca_components=np.ascontiguousarray(pca.components_),
        pca_mean=pca.mean_,
        scaler_mean=scaler.mean_,
        scaler_scale=scaler.scale_,
        coef=lr.coef_[0],
        intercept=lr.intercept_[0],
    )
    tmp.replace(path)
    info = dict(
        train_rows=len(y),
        train_images=len(np.unique(groups)),
        C=best,
        cv_auroc=means[best],
        cv_auroc_by_C=means,
        config=CONFIG,
        risk="-p_grounded",
        sklearn=sklearn.__version__,
        numpy=np.__version__,
        fitted_sha256=file_sha(path),
    )
    (out / "fit.json").write_text(
        json.dumps(info, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return path
