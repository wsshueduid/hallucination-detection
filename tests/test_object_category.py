"""CPU checks for the train-only category baseline."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from common.cache import names
from common.protocol import ROOT, SEEDS, read_json, rows
from evaluation.metrics import reference
from experiments.main.run import arguments, choose, compute
from methods.ObjectCategory.run import fit, predict, run


class ObjectCategoryTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame(
            dict(
                split=["train"] * 4 + ["test"] * 4,
                image_id=[1, 2, 3, 3, 4, 4, 5, 6],
                category=["dog", "dog", "dog", "cat", "cat", "dog", "cow", "cat"],
                hallucinated=[1, 0, 0, 1, 1, 1, 1, 0],
                occurrence=1,
            )
        )

    def test_train_only_and_unseen_category(self):
        d = self.frame
        test = d.split.eq("test")
        expected = np.array([[1.0], [1 / 3], [0.5], [1.0]])
        with tempfile.TemporaryDirectory() as folder:
            for truth in (0, 1, -1):
                d.loc[test, "hallucinated"] = truth
                result = run(d, {}, folder, "cpu", SEEDS)
                np.testing.assert_array_equal(result, expected)
            table = read_json(Path(folder) / "rates.json")
            self.assertEqual(table["rates"], {"cat": 1.0, "dog": 1 / 3})
            self.assertEqual(table["fallback"], 0.5)
            categories = d.loc[test, ["split", "category"]]
            np.testing.assert_array_equal(predict(categories, {}, folder, "cpu", ()), expected)

    def test_bad_training_data(self):
        d = self.frame
        train = d[d.split.eq("train")]
        for invalid in (
            d,
            train.iloc[:0],
            train.assign(occurrence=2),
            train.assign(hallucinated=-1),
            train.assign(category=""),
            pd.concat([train, train]),
        ):
            with self.assertRaises(ValueError):
                fit(invalid)
        with tempfile.TemporaryDirectory() as folder, self.assertRaisesRegex(ValueError, "overlap"):
            run(d.assign(image_id=1), {}, folder, "cpu", SEEDS)

    def test_reference_rates_and_scores(self):
        d = rows()
        root = ROOT / "methods/ObjectCategory/reference"
        table = fit(d[d.split.eq("train")])
        self.assertEqual(table, read_json(root / "rates.json"))
        self.assertEqual(table["fallback"], 2214 / 8496)
        self.assertEqual(len(table["rates"]), 79)
        test = d[d.split.eq("test")]
        unseen = test.loc[~test.category.isin(table["rates"]), "category"]
        self.assertEqual(unseen.tolist(), ["hair drier"] * 2)
        archived = reference(d, ["ObjectCategory"], SEEDS)["ObjectCategory"]
        scores = predict(test[["split", "category"]], {}, root, "cpu", SEEDS)
        np.testing.assert_array_equal(archived, scores)

    def test_modes_need_no_features(self):
        self.assertIn("ObjectCategory", choose("standard"))
        self.assertNotIn("ObjectCategory", choose("fixed"))
        self.assertEqual(names(["ObjectCategory"]), [])
        d = rows()
        with tempfile.TemporaryDirectory() as folder:
            expected = predict(d, {}, ROOT / "methods/ObjectCategory/reference", "cpu", SEEDS)
            for mode in ("fit", "replay", "predict"):
                args, methods = arguments(
                    ["--method", "ObjectCategory", "--mode", mode, "--output", folder]
                )
                got = compute(args, methods, d, "test", {"mentions_sha256": "test"})
                np.testing.assert_array_equal(got["ObjectCategory"], expected)
            args.checkpoints = Path(folder) / "checkpoints"
            got = compute(args, methods, d, "test", {})
            np.testing.assert_array_equal(got["ObjectCategory"], expected)


if __name__ == "__main__":
    unittest.main()
