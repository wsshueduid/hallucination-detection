"""CPU-only checks for the shipped COCO split, mentions, and generated token IDs."""

import csv
import unittest
from collections import Counter
from unittest.mock import patch

from common.token_alignment import spans
from datasets.COCO import COLUMNS, REFERENCE, manifest, split_ids
from datasets.COCO.annotations import merged_names
from datasets.COCO.prepare import mention_rows, read_captions


class FakeTokenizer:
    pieces = ["▁A", "▁stop", "▁si", "gn", "▁and", "▁dog", "."]

    def id_to_token(self, token_id):
        return self.pieces[token_id - 10]

    def decode(self, tokens, skip_special_tokens=True):
        pieces = [self.id_to_token(t) for t in tokens]
        return "".join(pieces).replace("▁", " ").strip()


class TestCOCO(unittest.TestCase):
    def test_frozen_data(self):
        images = manifest()
        records = read_captions(REFERENCE / "captions.json.gz", images)
        for split, n in [("train", 2500), ("test", 2498)]:
            self.assertEqual(len(split_ids(split)), n)
        self.assertEqual(set(split_ids("excluded")), {2299, 3553})
        self.assertEqual(list(images), list(records))
        self.assertEqual(len(images), 4998)
        counts, seen, previous = Counter(), set(), -1
        with (REFERENCE / "mentions.csv").open(encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            self.assertEqual(tuple(reader.fieldnames), COLUMNS)
            for row in reader:
                i = int(row["image_id"])
                site = (i, row["category"])
                self.assertNotIn(site, seen)
                seen.add(site)
                self.assertEqual(int(row["occurrence"]), 1)
                self.assertEqual(images[i]["split"], row["split"])
                seq = records[i]["tokens"]
                start, width = int(row["position"]) - 1, int(row["n_tokens"])
                self.assertGreaterEqual(start, 0)
                self.assertGreater(width, 0)
                self.assertLessEqual(start + width, len(seq))
                self.assertEqual(seq[start], int(row["token_id"]))
                self.assertGreater(int(row["row_id"]), previous)
                previous = int(row["row_id"])
                counts[row["split"], int(row["hallucinated"])] += 1
        self.assertEqual(
            counts,
            {
                ("train", 0): 6282,
                ("train", 1): 2214,
                ("test", 0): 6279,
                ("test", 1): 2175,
            },
        )

    def test_chair_qualifiers(self):
        words = "a baby dog by a toilet seat on a train track".split()
        self.assertEqual(
            list(merged_names(words, words)), [("baby dog", "dog"), ("toilet seat", "toilet")]
        )

    def test_token_span_and_repeated_mentions(self):
        tokens = [10, 11, 12, 13, 14, 15, 14, 15, 16]
        names = [("stop sign", "stop sign"), ("dog", "dog"), ("dog", "dog")]
        tok = FakeTokenizer()
        self.assertEqual(
            list(spans(tokens, tok, names)),
            [("stop sign", "stop sign", 2, 3), ("dog", "dog", 6, 1), ("dog", "dog", 8, 1)],
        )
        with self.assertRaises(ValueError):
            list(spans(tokens, tok, [("cat", "cat")]))
        data = {3: {"tokens": tokens, "caption": tok.decode(tokens)}}
        split = {3: {"split": "test"}}
        with patch("datasets.COCO.prepare.names", return_value=names):
            rows = list(mention_rows(data, split, tok, {3: {"dog"}}))
        self.assertEqual([r["hallucinated"] for r in rows], [1, 0])
        self.assertEqual([r["position"] for r in rows], [2, 6])

    def test_reject_mismatched_caption(self):
        records = {1: {"tokens": [10, 15], "caption": "A cat"}}
        with self.assertRaisesRegex(ValueError, "mismatch"):
            list(mention_rows(records, {1: {"split": "test"}}, FakeTokenizer(), {1: set()}))


if __name__ == "__main__":
    unittest.main()
