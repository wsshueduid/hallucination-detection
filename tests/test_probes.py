"""Regression tests for the three neural probes. No backbone, optimizer or GPU needed."""

import hashlib
import importlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
import torch

from methods._probes import (
    digest,
    load_head,
    save_head,
    split_indices,
    standardize_stats,
    training_cells,
)
from methods.HaloProbe.model import HaloProbe, inputs as halo_inputs
from methods.HaloProbe.sampler import balanced_draw
from methods.ONP.model import ONP, inputs
from methods.ONP.pca import project
from methods.ONP.run import predict

REF = Path(__file__).resolve().parents[1] / "methods" / "ONP" / "reference"
VIB = importlib.import_module("methods.VIB-Probe.run")


def sample_frame(sample):
    return pd.DataFrame(
        dict(
            row_id=sample["row_id"],
            image_id=sample["image_id"],
            occurrence=1,
            split=np.where(sample["train"], "train", "test"),
        )
    )


class TestProbes(unittest.TestCase):
    def test_archived_onp_scores(self):
        manifest = json.loads((REF / "manifest.json").read_text())
        for name, expected in manifest["artifacts"].items():
            self.assertEqual(hashlib.sha256((REF / name).read_bytes()).hexdigest(), expected)
        with np.load(REF / "example.npz", allow_pickle=False) as sample:
            z = project(sample["onp"], REF / "pca.npz")
            np.testing.assert_allclose(z, sample["projected"], rtol=2e-5, atol=1e-4)
            frame = sample_frame(sample)
            risk = predict(frame, {"onp": sample["onp"]}, REF, "cpu", manifest["seeds"])
            np.testing.assert_allclose(risk, sample["risks"], rtol=1e-5, atol=1e-5)
            # Frozen inference also works without training rows, labels or positions.
            test = frame.split.eq("test")
            subset = predict(frame[test], {"onp": sample["onp"][test]}, REF, "cpu", [42])
            np.testing.assert_allclose(subset, sample["risks"][:, :1], rtol=1e-5, atol=1e-5)

    def test_onp_layout(self):
        net = ONP()
        self.assertEqual(sum(t.numel() for t in net.parameters()), 4289)
        self.assertEqual(net.add.count_nonzero().item(), 0)
        net = load_head(REF, 42, net, "cpu")
        self.assertEqual(net.add.numel(), 32 * 64)
        self.assertEqual(sum(t.numel() for t in net.parameters()) - 4 * 32, 4161)
        x, d = inputs(np.ones((2, 128), np.float32), "cpu")
        self.assertEqual(tuple(x.shape), (2, 68))
        self.assertTrue(torch.all(x[:, 64:] == 0))
        self.assertEqual(tuple(d.shape), (2, 64))

    def test_reference_permutations(self):
        cfg = json.loads((REF / "manifest.json").read_text())
        for record in cfg["checkpoints"]:
            rng = np.random.default_rng(record["seed"])
            values = [digest(rng.permutation(np.arange(cfg["train"]))) for _ in range(10)]
            self.assertEqual(values, record["epoch_order_sha256"])

    def test_safe_checkpoint_round_trip(self):
        with tempfile.TemporaryDirectory() as out:
            model = load_head(REF, 42, ONP(), "cpu")
            save_head(out, 42, model, {"steps": 670})
            reloaded = load_head(out, 42, ONP(), "cpu")
            torch.testing.assert_close(model.state_dict(), reloaded.state_dict(), atol=0, rtol=0)
            metadata = json.loads((Path(out) / "seed42.json").read_text())
            self.assertEqual(metadata, {"steps": 670, "seed": 42, "parameters": 4289})

    def test_reject_overlap(self):
        with np.load(REF / "example.npz", allow_pickle=False) as sample:
            frame = sample_frame(sample)
            frame["image_id"] = 1
            with self.assertRaisesRegex(ValueError, "overlap"):
                split_indices(
                    frame, {"onp": sample["onp"]}, "onp", (4096,), np.float32, fitting=True
                )

    def test_halo_sampler(self):
        frame = pd.DataFrame(dict(position=[1, 20, 20, 21, 40, 41], occurrence=1))
        labels = np.array([0, 1, 1, 1, 0, 1])
        cells = training_cells(frame.position.to_numpy(), labels)
        self.assertEqual(len(cells), 2)
        draw = balanced_draw(cells, np.random.default_rng(42))
        np.testing.assert_array_equal(np.sort(draw), [0, 0, 1, 2, 3, 4])
        self.assertEqual(int(labels[draw].sum()), len(draw) // 2)
        x = halo_inputs(frame, np.zeros((6, 4099), np.float32), np.arange(6))
        np.testing.assert_array_equal(x[:, -1].numpy(), frame.position.to_numpy() / 512)
        self.assertTrue(torch.all(x[:, -3] == 1))
        self.assertTrue(torch.all(x[:, -2] == 0))
        self.assertEqual(sum(t.numel() for t in HaloProbe().parameters()), 525316)
        _, scale = standardize_stats(torch.ones(6, 2))
        self.assertTrue(torch.all(scale == 1))

    def test_vib_schedule_and_shapes(self):
        self.assertEqual(VIB.beta_for_step(0, 670), 0)
        self.assertAlmostEqual(VIB.beta_for_step(669, 670), 0.0003)
        with torch.device("meta"):
            net = VIB.VIBProbe().eval()
            self.assertEqual(sum(t.numel() for t in net.parameters()), 135275521)
            risk, mu, logvar = net(torch.empty(2, VIB.DIM, dtype=torch.float16))
        self.assertEqual(tuple(risk.shape), (2,))
        self.assertEqual(tuple(mu.shape), (2, 256))
        self.assertEqual(mu.shape, logvar.shape)


if __name__ == "__main__":
    unittest.main()
