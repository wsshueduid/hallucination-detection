"""Test the statistics independently and reject incompatible caches."""

import importlib
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

from common.protocol import (
    identity,
    rows,
    read_captions,
    CAPTIONS,
    METHODS,
    SEEDS,
    ROOT,
    read_frame,
)
from common.cache import read_cache, store, names
from evaluation.metrics import CategoryPairs, NAMES, reference, draws, summarize, verify_table


class ReproducibilityTests(unittest.TestCase):
    def test_method_registry(self):
        for m in METHODS:
            runner = importlib.import_module("methods." + m + ".run")
            self.assertTrue(callable(runner.run))
            self.assertIsInstance(names([m]), list)

    def test_weighted_and_tied_samples(self):
        ids = np.array([0, 0, 1, 2, 2, 3, 4, 4, 4])
        y = np.array([0, 0, 1, 1, 0, 0, 1, 1, 0], bool)
        pos = np.array([7, 8, 7, 7, 1, 7, 8, 5, 5])
        risk = np.array([0.5, 0.4, 0.5, 0.9, 0.6, 0.7, 0.3, 0.8, 0.8])
        weights = np.array([[1, 1, 1, 1, 1, 1], [0, 1, 2, 2, 1, 0], [1, 1, 1, 0, 0, 3]], np.int32)
        result = draws(y, pos, risk, ids, weights)
        for i, v in enumerate(weights):
            w = v[ids]
            wins = pairs = 0
            for a in np.flatnonzero(y):
                for b in np.flatnonzero(~y & (pos == pos[a])):
                    pairs += w[a] * w[b]
                    wins += w[a] * w[b] * ((risk[a] > risk[b]) + 0.5 * (risk[a] == risk[b]))
            expected = [
                roc_auc_score(y, risk, sample_weight=w),
                average_precision_score(y, risk, sample_weight=w),
                wins / pairs,
            ]
            np.testing.assert_allclose(result[i], expected, rtol=0, atol=1e-12)

    def test_category_pairs_and_macro(self):
        # A has four winning pairs. B has one reversed pair. C has no positives.
        test = pd.DataFrame(dict(category=list("AAAABBC"), hallucinated=[1, 1, 0, 0, 1, 0, 0]))
        ids = np.array([0, 1, 2, 3, 2, 1, 4])
        w = np.array([[1, 1, 1, 1, 1], [2, 1, 2, 1, 0], [3, 0, 1, 1, 0]], np.int32)
        groups = CategoryPairs(test, ids, w)
        auc, individual = groups.draws(np.array([1, 1, 0, 0, 0, 1, 0]))
        np.testing.assert_allclose(auc, [[0.8, 0.5], [9 / 11, 0.5], [1, 1]])
        np.testing.assert_allclose(individual, [1, 0, np.nan])
        np.testing.assert_array_equal(groups.n_valid, [2, 2, 1])
        np.testing.assert_array_equal(groups.table.eligible_resamples, [2, 1, 0])
        np.testing.assert_allclose(groups.table.pair_share_pct, [80, 20, 0])
        np.testing.assert_allclose(groups.table.macro_share_pct, [50, 50, 0])
        tied, _ = groups.draws(np.array([1, 1, 1, 1, 2, 2, 3]))
        np.testing.assert_array_equal(tied, np.full((3, 2), 0.5))
        with self.assertRaisesRegex(ValueError, "both labels"):
            CategoryPairs(test, ids, np.vstack([w, [0, 0, 0, 0, 5]]))

    def test_cache_integrity(self):
        with tempfile.TemporaryDirectory() as folder:
            x = np.array([0.5, 0.4, 0.3])
            store(folder, "pas", "input-A", x, {})
            np.testing.assert_array_equal(read_cache(folder, "pas", "input-A", 3), x)
            with self.assertRaises(ValueError):
                read_cache(folder, "pas", "input-B", 3)
            with (Path(folder) / "pas.npy").open("ab") as f:
                f.write(b"bad")
            with self.assertRaises(ValueError):
                read_cache(folder, "pas", "input-A", 3)

    def test_hidden_labels_and_changed_token(self):
        d = rows()
        cap = read_captions(CAPTIONS, d)
        original = identity(d, cap)
        d["hallucinated"] = 1 - d.hallucinated
        self.assertEqual(identity(d, cap), original)
        cap["records"][0]["tokens"][-1] += 1
        self.assertNotEqual(identity(d, cap), original)

    def test_all_archived_point_estimates(self):
        d = rows()
        a = reference(d, METHODS, SEEDS)
        with tempfile.TemporaryDirectory() as folder:
            result = summarize(d, a, SEEDS, Path(folder), 2)
            cats = read_frame(Path(folder) / "categories.csv")
        active = cats.pairs.gt(0)
        self.assertEqual((len(cats), active.sum(), cats.pairs.sum()), (80, 74, 453217))
        self.assertEqual(cats.loc[active, ["real", "hallucinated"]].to_numpy().sum(), 8133)
        self.assertTrue(cats.loc[~active, list(METHODS)].eq("").all().all())
        self.assertTrue(cats.loc[active, "ObjectCategory"].astype(float).eq(50).all())
        ref = read_frame(ROOT / "results/reference.csv").set_index(["method", "metric"])
        point = result.set_index(["method", "metric"]).score_pct
        self.assertEqual(set(point.index), {(m, k) for m in METHODS for k in NAMES})
        self.assertEqual(len(point), 60)
        np.testing.assert_allclose(point, ref.loc[point.index, "score_pct"], rtol=0, atol=1e-10)
        with self.assertRaisesRegex(ValueError, "Missing"):
            verify_table(result.iloc[:-1], ROOT / "results/reference.csv")

    def test_fixed_risks(self):
        d = rows()
        names_ = ["TokenPosition", "SVAR", "PAS", "T-VHD", "IC", "GLSim", "VisER"]
        a = reference(d, names_, SEEDS)
        with np.load(ROOT / "reproducibility/reference/signals.npz", allow_pickle=False) as z:
            sub = d[d.row_id.isin(z["row_id"])].reset_index(drop=True)
            mask = d.loc[d.split.eq("test"), "row_id"].isin(z["row_id"]).to_numpy()
            for m in names_:
                if m == "VisER":
                    continue  # tau requires the complete calibration sample
                fun = importlib.import_module("methods." + m + ".run").run
                result = fun(sub.drop(columns=["hallucinated"]), z, None, "cpu", SEEDS)
                np.testing.assert_allclose(a[m][mask], result, atol=1e-12, rtol=0)
