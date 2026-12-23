"""Check six frozen images before spending GPU time on the full replay."""

import argparse
from pathlib import Path
import numpy as np
from common.protocol import (
    ROOT,
    REF,
    rows,
    CAPTIONS,
    read_captions,
    SEEDS,
    check_images,
    KEYS,
    write_json,
)
from methods.ONP.run import predict


def difference(current, reference):
    a, b = current.astype(np.float64), reference.astype(np.float64)
    if a.shape != b.shape or not np.isfinite(a).all():
        raise ValueError("Invalid array")
    delta = np.abs(a - b)
    report = {
        "max_abs": float(delta.max()),
        "mean_abs": float(delta.mean()),
        "exact": bool(np.array_equal(a, b)),
    }
    if a.ndim > 1 and a.shape[-1] > 4:
        a, b = a.reshape(len(a), -1), b.reshape(len(b), -1)
        denom = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
        if np.all(denom > 0):
            report["min_cosine"] = float(((a * b).sum(1) / denom).min())
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-path", type=Path)
    p.add_argument("--data-root", type=Path)
    p.add_argument("--jlist-path", type=Path, help="Run just the upstream JAMES adapter")
    p.add_argument("--device", default="cuda")
    p.add_argument("--output", type=Path, default=Path("outputs/smoke"))
    args = p.parse_args()
    if bool(args.model_path) != bool(args.data_root) or (args.jlist_path and not args.model_path):
        p.error("Supply both --model-path and --data-root to replay images")
    with np.load(REF / "signals.npz", allow_pickle=False) as z:
        d = rows()
        d = d[d.row_id.isin(z["row_id"])].reset_index(drop=True)
        np.testing.assert_array_equal(d.row_id, z["row_id"])
        features = {k: z[k] for k in z.files if k != "row_id"}
    ref = ROOT / "methods" / "ONP" / "reference"
    with np.load(ref / "example.npz", allow_pickle=False) as z:
        np.testing.assert_array_equal(d.row_id, z["row_id"])
        expected = z["risks"]
    mode = "cpu"
    actual = predict(d[KEYS], features, ref, "cpu", SEEDS)
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=2e-5)
    result = {"reference_head_cpu": difference(actual, expected)}
    if args.model_path:
        from common.extraction import Replay, EAGER, SDPA, detector
        from models.llava_1_5 import read_image
        from datasets.COCO import manifest, image_path
        import torch
        import gc

        cap = read_captions(CAPTIONS, d)
        check_images(args.data_root, set(d.image_id))
        data = d[KEYS]
        if args.jlist_path:
            mode = "james"
            vals = detector("JAMES").extract(
                data,
                cap,
                args.model_path,
                args.data_root,
                args.device,
                args.jlist_path,
                args.output / "james_blocks",
            )
        else:
            mode = "llava"
            seq = {r["image_id"]: r["tokens"] for r in cap["records"]}
            files = manifest()
            vals = {}
            for engine, keys in (("sdpa", SDPA), ("eager", EAGER)):
                worker = Replay(args.model_path, args.device, cap, keys, engine)
                try:
                    for i, ix in data.groupby("image_id", sort=False).indices.items():
                        pic = read_image(image_path(args.data_root, files[i]))
                        found = worker.one(data.iloc[ix], seq[i], pic)
                        for k, v in found.items():
                            vals.setdefault(k, np.empty_like(features[k]))[ix] = v
                finally:
                    worker.close()
                del worker
                gc.collect()
                torch.cuda.empty_cache()
            result["onp_risk"] = difference(predict(data, vals, ref, args.device, SEEDS), expected)
        result.update({k: difference(v, features[k]) for k, v in vals.items()})
    for name, r in result.items():
        print(name, r)
    # GPU differences are diagnostic measurements, not pass/fail tolerances.
    write_json(args.output / (mode + ".json"), result)


if __name__ == "__main__":
    main()
