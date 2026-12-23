"""Small CPU regressions for the JAMES adapter and classifier."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from methods.JAMES.evaluate import predict
from methods.JAMES.extract import _load_block, _save_block, make_mentions
from methods.JAMES.protocol import JLIST_IDS, validate_rows
from methods.JAMES.run import predict as evaluate_frame, run


class JamesTests(unittest.TestCase):
    def test_multitoken_adapter(self):
        rows = pd.DataFrame([dict(row_id=9, position=2, n_tokens=2, token_id=8, word="Stop sign")])
        constructor = lambda *args: args
        self.assertEqual(make_mentions(rows, [3, 8, 9], constructor), [("stop", 8, 1)])
        with self.assertRaises(ValueError):
            make_mentions(rows, [3, 8], constructor)
        with self.assertRaises(ValueError):
            make_mentions(rows, [3, 6, 9], constructor)

    def test_split_guards(self):
        frame = pd.DataFrame(
            dict(
                image_id=[23, 54],
                row_id=[1, 4],
                occurrence=[1, 1],
                category=["teddy bear", "cup"],
                split=["train", "test"],
            )
        )
        validate_rows(frame)
        self.assertTrue({2299, 3553} <= JLIST_IDS)
        with self.assertRaisesRegex(ValueError, "J-List"):
            validate_rows(frame.assign(image_id=[23, 2299]))
        with self.assertRaisesRegex(ValueError, "overlap"):
            validate_rows(frame.assign(image_id=[23, 23]))

    def test_project_image_overlap(self):
        from common.protocol import splits

        train, test = splits()
        self.assertEqual(len(JLIST_IDS & set(train)), 7)
        self.assertFalse(JLIST_IDS & set(test))

    def test_block_integrity(self):
        ids = np.array([5, 8])
        h = np.zeros((2, 4096), dtype=np.float16)
        v = np.zeros((2, 162), dtype=np.float64)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "block.npz"
            self.assertIsNone(_load_block(path, ids))
            _save_block(path, ids, h, v)
            np.testing.assert_array_equal(_load_block(path, ids)[0], h)
            with self.assertRaisesRegex(ValueError, "order"):
                _load_block(path, ids[::-1])
            path.write_bytes(b"invalid")
            with self.assertRaisesRegex(ValueError, "Damaged"):
                _load_block(path, ids)

    def test_head_round_trip_without_test_labels(self):
        rng = np.random.default_rng(42)
        n_train = 100
        frame = pd.DataFrame(
            dict(
                row_id=np.arange(103),
                image_id=np.arange(103) // 2 + 600000,
                occurrence=1,
                category=(["a", "b"] * 52)[:103],
                split=["train"] * n_train + ["test"] * 3,
                hallucinated=[1, 0] * 50 + [np.nan] * 3,
            )
        )
        h = rng.normal(size=(103, 4096)).astype(np.float16)
        v = rng.normal(size=(103, 162))
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            risk = run(frame, dict(james_hidden=h, james_lens=v), out, "cpu", (42, 1042, 2042))
            self.assertEqual(risk.shape, (3, 1))
            self.assertTrue(np.all((risk <= 0) & (risk >= -1)))
            info = json.loads((out / "fit.json").read_text(encoding="utf-8"))
            self.assertEqual(info["train_rows"], n_train)
            self.assertEqual(info["train_images"], 50)
            np.testing.assert_allclose(risk[:, 0], predict(out / "fitted.npz", h[-3:], v[-3:]))
            test = frame.iloc[-3:].drop(columns=["hallucinated"])
            cache = {"james_hidden": h[-3:], "james_lens": v[-3:]}
            np.testing.assert_array_equal(risk, evaluate_frame(test, cache, out, "cpu", ()))


if __name__ == "__main__":
    unittest.main()
