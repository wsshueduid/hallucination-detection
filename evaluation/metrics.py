"""Image-paired bootstrap of per-seed ranking metrics for first mentions."""

import numpy as np
import pandas as pd

from common.protocol import MULTI, REF, read_frame, splits

NAMES = ("auc", "aupr", "matched", "category", "category_macro")
BOOT_SEED = 20261212


def _prefix(z, cols):
    out = np.zeros((len(z), len(cols) + 1), dtype=np.int32, order="F")
    np.cumsum(z[:, cols], axis=1, dtype=np.int32, out=out[:, 1:])
    return out


def draws(y, pos, risk, img, weights):
    """Match each positive against all negatives, then only within position.

    Columns in weights are images. A tie receives half a win. Average precision
    is the mean of precision at each positive's score, including all its ties.
    """
    risk = np.asarray(risk, dtype=np.float64)
    if risk.shape != y.shape or not np.isfinite(risk).all() or not y.any() or y.all():
        raise ValueError("Need a finite score per mention and both classes")
    # Sort descending in risk. Count those ranking above and those tied or above.
    c, h = np.flatnonzero(~y), np.flatnonzero(y)
    c = c[np.argsort(-risk[c])]
    h = h[np.argsort(-risk[h])]
    left = np.searchsorted(-risk[c], -risk[h])
    right = np.searchsorted(-risk[c], -risk[h], side="right")
    last = np.searchsorted(-risk[h], -risk[h], side="right")
    # Within-position concordance. Pair counts, not per-position AUROCs, are pooled.
    order = c[np.lexsort((risk[c], pos[c]))]
    begin = np.searchsorted(pos[order], pos[h])
    end = np.searchsorted(pos[order], pos[h], side="right")
    lo = np.empty_like(begin)
    hi = np.empty_like(begin)
    for p in np.unique(pos[h]):
        k = np.flatnonzero(pos[h] == p)
        a, b = begin[k[0]], end[k[0]]
        z = risk[order[a:b]]
        lo[k] = a + np.searchsorted(z, risk[h[k]])
        hi[k] = a + np.searchsorted(z, risk[h[k]], side="right")
    if not (end > begin).any():
        raise ValueError("No eligible pair at the same token position")
    out = np.empty((len(weights), 3))
    for i in range(0, len(weights), 96):
        z = weights[i : i + 96]
        wh = z[:, img[h]]
        fc, th = _prefix(z, img[c]), _prefix(z, img[h])
        a, b = fc[:, -1].astype(float), th[:, -1].astype(float)
        win = (2 * a[:, None] - fc[:, left] - fc[:, right]) * wh
        true = th[:, last]
        prec = true / np.maximum(1, true + fc[:, right])
        wc = _prefix(z, img[order])
        match = (wc[:, lo] + wc[:, hi] - 2 * wc[:, begin]) * wh
        pairs = ((wc[:, end] - wc[:, begin]) * wh).sum(1)
        if (a * b * pairs == 0).any():
            raise ValueError(
                "Undefined bootstrap draw. Inspect test class counts and matched pairs."
            )
        out[i : i + len(z)] = np.column_stack(
            [win.sum(1) / (2 * a * b), (wh * prec).sum(1) / b, match.sum(1) / (2 * pairs)]
        )
    return out


class CategoryPairs:
    """Pair hallucinated and real mentions of the same category, at any position."""

    def __init__(self, test, img, weights):
        self.img = img
        self.weights = weights
        y = test.hallucinated.to_numpy(bool)
        self.groups = []
        meta = []
        pairs = []
        for name, rows in test.groupby("category", sort=True).indices.items():
            h, c = rows[y[rows]], rows[~y[rows]]
            self.groups.append((h, c))
            # All mentions of a resampled image get the same multiplicity.
            count = weights[:, img[h]].sum(1) * weights[:, img[c]].sum(1)
            pairs.append(count)
            meta.append(
                dict(
                    category=name,
                    real=len(c),
                    hallucinated=len(h),
                    pairs=len(h) * len(c),
                    eligible_resamples=int((count[1:] > 0).sum()),
                )
            )
        self.pairs = np.column_stack(pairs)
        self.valid = self.pairs > 0
        self.n_valid = self.valid.sum(1)
        if not self.n_valid.all():
            raise ValueError("No category with both labels in the sample or a bootstrap draw")
        self.table = pd.DataFrame(meta)
        self.table["pair_share_pct"] = 100 * self.pairs[0] / self.pairs[0].sum()
        self.table["macro_share_pct"] = 100 * self.valid[0] / self.n_valid[0]

    def draws(self, risk):
        """Return pair-weighted and macro AUROCs, and the original class AUROCs."""
        wins = np.zeros(self.pairs.shape, dtype=float)
        for j, (h, c) in enumerate(self.groups):
            if not len(h) or not len(c):
                continue
            # Weighted counts below each positive score plus half the tied count.
            c = c[np.argsort(risk[c])]
            lo = np.searchsorted(risk[c], risk[h])
            hi = np.searchsorted(risk[c], risk[h], side="right")
            wc = _prefix(self.weights, self.img[c])
            wh = self.weights[:, self.img[h]]
            wins[:, j] = ((wc[:, lo] + wc[:, hi]) * wh).sum(1) / 2
        pooled = wins.sum(1) / self.pairs.sum(1)
        # A missing label removes the category only for this draw, for every method.
        auc = np.divide(wins, self.pairs, out=np.full_like(wins, np.nan), where=self.valid)
        macro = np.nansum(auc, axis=1) / self.n_valid
        return np.column_stack([pooled, macro]), auc[0]


def reference(d, methods, seeds):
    f = read_frame(REF / "scores.csv.gz")
    test = d.loc[d.split.eq("test")].reset_index(drop=True)
    for key in ("row_id", "image_id", "position", "token_id", "n_tokens"):
        np.testing.assert_array_equal(
            f[key], test[key], err_msg="Scores require the fixed caption archive"
        )
    return {
        m: f[[f"{m}__{s}" for s in seeds] if m in MULTI else [m]].to_numpy(float) for m in methods
    }


def summarize(d, scores, seeds, output, repeats=2000):
    """Compute metrics before averaging seeds. Pair images across all methods."""
    if repeats < 2:
        raise ValueError("At least 2 bootstrap draws required")
    output.mkdir(parents=True, exist_ok=True)
    test = d[d.split.eq("test")].reset_index(drop=True)
    ids = splits()[1]
    idx = pd.Index(ids).get_indexer(test.image_id)
    if idx.min() < 0:
        raise ValueError("A test row has no resampling unit")
    n = len(ids)
    w = np.ones((1 + repeats, n), dtype=np.int32)
    w[1:] = np.random.default_rng(BOOT_SEED).multinomial(n, np.full(n, 1 / n), size=repeats)
    y = test.hallucinated.to_numpy(bool)
    pos = test.position.to_numpy(int)
    categories = CategoryPairs(test, idx, w)
    count = categories.n_valid
    print(
        f"Eligible categories: {count[0]} in the test set, "
        f"{count[1:].mean():.2f} on average across draws ({count[1:].min()}–{count[1:].max()})"
    )
    frame = test[["row_id", "image_id", "position", "token_id", "n_tokens"]].copy()
    per_seed = []
    series = {}
    for m, arr in scores.items():
        ss = seeds if m in MULTI else ("fixed",)
        arr = np.asarray(arr)
        if arr.shape != (len(test), len(ss)):
            raise ValueError(f"{m} score matrix has unexpected shape {arr.shape}")
        runs, by_category = [], []
        for seed, v in zip(ss, arr.T, strict=True):
            frame[m if seed == "fixed" else f"{m}__{seed}"] = v
            x = draws(y, pos, v, idx, w)
            category_scores, individual = categories.draws(v)
            x = np.column_stack([x, category_scores])
            by_category.append(individual)
            per_seed.append(dict(method=m, seed=seed, **dict(zip(NAMES, 100 * x[0]))))
            runs.append(x)
        series[m] = np.mean(runs, axis=0) * 100
        categories.table[m] = np.mean(by_category, axis=0) * 100
    records = []
    for m, a in series.items():
        for j, k in enumerate(NAMES):
            r = dict(
                method=m,
                metric=k,
                score_pct=a[0, j],
                bootstrap_se_pp=a[1:, j].std(ddof=1),
                resamples=repeats,
            )
            if "ONP" in series and m != "ONP":
                delta = series["ONP"][:, j] - a[:, j]
                l, u = np.percentile(delta[1:], [2.5, 97.5])
                r.update(onp_minus_method_pp=delta[0], ci95_low_pp=l, ci95_high_pp=u)
            records.append(r)
        print(f"{m:15s} " + "  ".join(f"{k} {v:.2f}" for k, v in zip(NAMES, a[0])), flush=True)
    result = pd.DataFrame(records)
    for f, name in [
        (result, "metrics"),
        (frame, "scores"),
        (pd.DataFrame(per_seed), "per_seed"),
        (categories.table, "categories"),
    ]:
        f.to_csv(output / (name + ".csv"), index=False, float_format="%.17g")
    return result


def verify_table(results, path, atol=2e-10):
    expected = read_frame(path).set_index(["method", "metric"])
    got = results.set_index(["method", "metric"])
    required = {(m, k) for m in results.method.unique() for k in NAMES}
    if not (
        required
        and expected.index.is_unique
        and got.index.is_unique
        and set(got.index) == required
        and required <= set(expected.index)
    ):
        raise ValueError("Missing, unknown or repeated method/metric pair")
    cols = ["score_pct", "bootstrap_se_pp", "resamples"]
    np.testing.assert_allclose(got[cols], expected.loc[got.index, cols], rtol=0, atol=atol)
    print(f"Verified {len(got)} metric estimates and bootstrap standard errors")
