"""Test restart behavior without using model weights or image files."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from common.cache import read_cache
from common.extraction import replay_group
from common.protocol import CAPTIONS, KEYS, identity, read_captions, rows


class TestReplay(unittest.TestCase):
    def test_restart_and_original_positions(self):
        frame = rows()
        captions = read_captions(CAPTIONS, frame)
        # Two blocks. Scramble the rows to include non-contiguous object groups.
        ids = frame.image_id.unique()[:23]
        frame = frame.loc[frame.image_id.isin(ids), KEYS].sample(frac=1, random_state=42)
        source = identity(frame, captions)

        def features(group, tokens, image):
            self.assertNotIn("hallucinated", group)
            self.assertTrue(tokens)
            return {"pas": group.row_id.to_numpy(dtype=float)}

        with tempfile.TemporaryDirectory() as folder, patch(
            "common.extraction.image_path"
        ), patch("common.extraction.read_image"), patch("common.extraction.Replay") as worker:
            worker.return_value.one.side_effect = features
            args = (frame, captions, None, None, "cpu", Path(folder), {"pas"},
                    "eager", {"source": source})
            replay_group(*args)
            self.assertEqual(worker.return_value.one.call_count, len(ids))
            replay_group(*args)
            worker.assert_called_once()
            block = next(Path(folder).glob("blocks/*/00020.npz"))
            block.write_bytes(b"interrupted transfer")
            replay_group(*args)
            self.assertEqual(worker.return_value.one.call_count, len(ids) + 3)
            actual = read_cache(folder, "pas", source, len(frame))
            np.testing.assert_array_equal(actual, frame.row_id)
