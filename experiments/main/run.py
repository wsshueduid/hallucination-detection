"""Reproduce the LLaVA-1.5-7B COCO first-mention table, one stage at a time."""

import argparse
import gc
from importlib import import_module
from pathlib import Path

import numpy as np

from common.protocol import (
    ROOT,
    METHODS,
    MULTI,
    SEEDS,
    KEYS,
    CAPTIONS,
    MENTIONS,
    check_images,
    identity,
    rows,
    read_captions,
    sha,
    write_json,
    read_json,
)
from common.cache import names, read_cache
from evaluation.metrics import summarize, reference, verify_table
from reproducibility.check import check, environment

# Deterministic fits (JAMES and the category table) also use training labels.
FITTED = (*MULTI, "JAMES", "ObjectCategory")


def choose(name):
    if name == "all":
        return METHODS
    if name == "standard":
        return tuple(m for m in METHODS if m != "JAMES")
    if name == "fixed":
        return tuple(m for m in METHODS if m not in FITTED)
    if name not in METHODS:
        raise ValueError(f"Unknown method {name}")
    return (name,)


def arguments(argv=None):
    defaults = read_json(ROOT / "configs" / "main.json")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=["llava-1.5-7b"])
    p.add_argument("--dataset", choices=["coco"])
    p.add_argument("--method", choices=["all", "standard", "fixed", *METHODS])
    p.add_argument("--seeds", nargs="+", type=int)
    p.add_argument("--bootstrap", type=int)
    p.add_argument(
        "--mode",
        choices=["scores", "extract", "fit", "predict", "replay"],
        help="scores uses archived risks. replay runs extract followed by fit.",
    )
    p.add_argument("--device", help="cpu, cuda or cuda:N")
    p.add_argument("--data-root", type=Path)
    p.add_argument("--model-path", type=Path)
    p.add_argument("--jlist-path", type=Path)
    p.add_argument("--captions", type=Path, default=CAPTIONS)
    p.add_argument("--mentions", type=Path, default=MENTIONS)
    p.add_argument("--cache", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument(
        "--checkpoints", type=Path, help="Parent containing a subdirectory per fitted model"
    )
    p.set_defaults(**defaults)
    a = p.parse_args(argv)
    a.seeds = tuple(a.seeds)
    if len(set(a.seeds)) != len(a.seeds) or min(a.seeds) < 0 or a.bootstrap < 2:
        p.error("Use distinct nonnegative seeds and at least 2 bootstrap draws")
    methods = choose(a.method)
    if a.mode == "scores":
        if any(s not in SEEDS for s in a.seeds):
            p.error("Archived runs are available for seeds 42, 1042, 2042")
        if sha(a.captions) != sha(CAPTIONS) or sha(a.mentions) != sha(MENTIONS):
            p.error("The scores mode requires the exact bundled captions and labels")
    if a.mode in ("replay", "extract") and names(methods):
        if not a.data_root or not a.model_path:
            p.error("Image replay needs --data-root and --model-path")
        if "JAMES" in methods and not a.jlist_path:
            p.error("Supply --jlist-path for JAMES, or use --method standard")
    return a, methods


def artifacts(method, directory, seeds):
    if method == "JAMES":
        paths = ["fitted.npz"]
    elif method == "ObjectCategory":
        paths = ["rates.json"]
    else:
        paths = [f"seed{s}.npz" for s in seeds]
        if method == "ONP":
            paths.append("pca.npz")
    return {f: sha(directory / f) for f in paths}


def compute(args, methods, d, capsule, meta):
    # Preserve row order for predictions. Detectors get no test labels.
    masked = d.copy()
    masked.loc[masked.split.eq("test"), "hallucinated"] = -1
    scores = {}
    meta["checkpoints"] = {}
    for m in methods:
        print("Processing", m, flush=True)
        impl = import_module(f"methods.{m}.run")
        f = {k: read_cache(args.cache, k, capsule, len(d)) for k in names([m])}
        if args.mode == "predict" and m in FITTED:
            if args.checkpoints:
                directory = args.checkpoints / m
                saved = read_json(directory / "run_manifest.json")
            elif m in ("ONP", "ObjectCategory"):
                directory = ROOT / "methods" / m / "reference"
                saved = read_json(directory / "manifest.json")
            else:
                raise ValueError(f"Use --checkpoints for {m} or run --mode fit")
            digests = artifacts(m, directory, args.seeds)
            if any(saved["artifacts"].get(k) != v for k, v in digests.items()):
                raise ValueError(f"Checkpoint mismatch for {m}. Use weights from one fit.")
            meta["checkpoints"][m] = digests
            scores[m] = impl.predict(masked[KEYS], f, directory, args.device, args.seeds)
        else:
            target = args.output / "checkpoints" / m
            target.mkdir(parents=True, exist_ok=True)
            data = masked if m in FITTED else masked[KEYS]
            scores[m] = impl.run(data, f, target, args.device, args.seeds)
            if m in FITTED:
                digests = artifacts(m, target, args.seeds)
                meta["checkpoints"][m] = digests
                write_json(
                    target / "run_manifest.json",
                    dict(
                        identity=capsule, mentions_sha256=meta["mentions_sha256"], artifacts=digests
                    ),
                )
        del f
        gc.collect()
    return scores


def main(argv=None):
    args, methods = arguments(argv)
    check()
    if sha(args.captions) != sha(CAPTIONS) or sha(args.mentions) != sha(MENTIONS):
        binding = args.mentions.with_suffix(".pair.json")
        if not binding.exists() or read_json(binding) != dict(
            mentions_sha256=sha(args.mentions), captions_sha256=sha(args.captions)
        ):
            raise ValueError(
                "Rebuild the mention table for these exact captions with datasets.COCO.prepare"
            )
    d = rows(args.mentions)
    captions = read_captions(args.captions, d)
    capsule = identity(d, captions)
    meta = dict(
        mode=args.mode,
        methods=list(methods),
        seeds=list(args.seeds),
        bootstrap=args.bootstrap,
        identity=capsule,
        mentions_sha256=sha(args.mentions),
        captions_sha256=sha(args.captions),
        environment=environment(args.device),
    )
    if args.mode in ("replay", "extract") and names(methods):
        from common.extraction import extract

        if "JAMES" in methods:
            check_images(args.data_root, set(d.image_id))
        extract(
            d[KEYS],
            captions,
            args.model_path,
            args.data_root,
            args.device,
            args.cache,
            names(methods),
            args.jlist_path,
        )
    if args.mode == "extract":
        write_json(args.cache / ("extract_" + args.method + ".json"), meta)
        return
    if args.mode == "scores":
        scores = reference(d, methods, args.seeds)
    else:
        scores = compute(args, methods, d, capsule, meta)
        meta["cache"] = {k: sha(args.cache / (k + ".json")) for k in names(methods)}
    metrics = summarize(d, scores, args.seeds, args.output, args.bootstrap)
    if args.mode == "scores" and args.seeds == SEEDS and args.bootstrap == 2000:
        verify_table(metrics, ROOT / "results" / "reference.csv")
    meta["outputs"] = {
        p: sha(args.output / p)
        for p in ("metrics.csv", "scores.csv", "per_seed.csv", "categories.csv")
    }
    write_json(args.output / "run.json", meta)


if __name__ == "__main__":
    main()
