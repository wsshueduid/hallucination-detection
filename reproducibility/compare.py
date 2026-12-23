"""Localize differences between two runs. Never silently take an inner join."""

import argparse
from pathlib import Path
import numpy as np

from common.cache import SPECS, read_cache
from common.protocol import REF, ROOT, CAPTIONS, read_json, read_frame, write_json


def captions(source, other):
    def parse(p):
        data = read_json(p)
        d = {r["image_id"]: r["tokens"] for r in data["records"]}
        if len(d) != len(data["records"]):
            raise ValueError("Repeated caption ID")
        return data["prefix"], d

    p, a = parse(source)
    q, b = parse(other)
    if p != q or set(a) != set(b):
        raise ValueError("Different prompts or image inventories")
    diffs = []
    for i, x in a.items():
        y = b[i]
        if x == y:
            continue
        j = next((j for j, (u, v) in enumerate(zip(x, y)) if u != v), min(len(x), len(y)))
        diffs.append(dict(image_id=i, position=j + 1, reference=x[j : j + 1], current=y[j : j + 1]))
    return dict(images=len(a), changed=len(diffs), first_difference=diffs)


def scores(source, other):
    a, b = read_frame(source), read_frame(other)
    keys = ["row_id", "image_id", "position", "token_id", "n_tokens"]
    if not a.row_id.is_unique or not b.row_id.is_unique or set(a.row_id) != set(b.row_id):
        raise ValueError(
            "Different mentions. Compare caption token sequences before comparing scores."
        )
    a = a.set_index("row_id", drop=False).loc[b.row_id].reset_index(drop=True)
    if not a[keys].equals(b[keys]):
        raise ValueError("One or more row IDs correspond to different objects")
    result = {}
    for c in b.columns:
        if c in keys:
            continue
        if c not in a:
            raise ValueError(f"No reference for {c}")
        delta = np.abs(a[c].to_numpy(float) - b[c].to_numpy(float))
        if not np.isfinite(delta).all():
            raise ValueError("Non-finite score")
        result[c] = dict(
            mean_abs=float(delta.mean()),
            max_abs=float(delta.max()),
            largest_row_id=int(b.row_id.iloc[np.argmax(delta)]) if delta.max() else None,
        )
    if not result:
        raise ValueError("No score columns")
    return result


def metrics(source, other):
    def frame(path):
        table = read_frame(path).set_index(["method", "metric"])
        if not table.index.is_unique:
            raise ValueError("Method and metric must identify a single result")
        return table

    a, b = frame(source), frame(other)
    diff = b.score_pct - a.loc[b.index].score_pct
    return {m + "/" + k: round(float(x), 10) for (m, k), x in diff.items()}


def features(source, other, key):
    meta = read_json(source / (key + ".json"))
    a, b = [read_cache(folder, key, meta["identity"], meta["rows"]) for folder in (source, other)]
    errors, cos = [], []
    for i in range(0, len(a), 64):
        x, y = [m[i : i + 64].reshape(len(m[i : i + 64]), -1).astype(np.float64) for m in (a, b)]
        errors.extend(np.max(abs(x - y), axis=1))
        if x.shape[1] > 4:
            w = np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1)
            good = w > 0
            cos.extend((x * y).sum(axis=1)[good] / w[good])
    return dict(
        rows=len(a),
        max_abs=float(np.max(errors)),
        p95_row_max_abs=float(np.quantile(errors, 0.95)),
        min_cosine=float(min(cos)) if cos else None,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=["captions", "scores", "features", "metrics"])
    p.add_argument("--reference", type=Path)
    p.add_argument("--current", type=Path, required=True)
    p.add_argument("--signal", choices=sorted(SPECS), default="onp")
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    if a.kind == "features":
        if a.reference is None:
            p.error("Pass the reference cache directory")
        r = features(a.reference, a.current, a.signal)
    else:
        func, path = {
            "captions": (captions, CAPTIONS),
            "scores": (scores, REF / "scores.csv.gz"),
            "metrics": (metrics, ROOT / "results" / "reference.csv"),
        }[a.kind]
        r = func(a.reference or path, a.current)
    dest = a.output or Path("outputs") / ("comparison_" + a.kind + ".json")
    write_json(dest, r)
    print({k: v for k, v in r.items() if k != "first_difference"})
    print(dest)


if __name__ == "__main__":
    main()
