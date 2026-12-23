"""Rebuild the first-mention CSV from generated token IDs and COCO annotations."""

import argparse
import csv
import gzip
import json
import os
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile

from common.token_alignment import spans
from datasets.COCO import COLUMNS, REFERENCE, image_path, manifest, sha256
from datasets.COCO.annotations import ground_truth, names


def read_captions(path, images):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        data = json.load(f)
    expected = json.loads((REFERENCE / "prompt.json").read_text(encoding="utf-8"))
    if not all(data.get(k) == v for k, v in expected.items()):
        raise ValueError("Wrong LLaVA prompt or input prefix")
    rows = data["records"]
    by_id = {r["image_id"]: r for r in rows}
    if len(rows) != len(by_id) or by_id.keys() != images.keys():
        raise ValueError("Expected one caption per image in the active train/test split")
    return by_id


def mention_rows(records, images, tokenizer, truth):
    # Historical IDs count all mentions, including repeated names. Keep the
    # holes left by removing images 3553 and 2299. IDs are identifiers only.
    next_id = 0
    for i, image in images.items():
        rec = records[i]
        tokens = rec["tokens"]
        if not (1 <= len(tokens) <= 512) or any(
            type(t) is not int or t < 0 or t in (2, 32000, 32001) for t in tokens
        ):
            raise ValueError(f"Invalid token stream for image {i}")
        caption = tokenizer.decode(tokens, skip_special_tokens=True)
        if caption != rec["caption"]:
            raise ValueError(f"Caption/token mismatch for image {i}")
        try:
            found = list(spans(tokens, tokenizer, names(caption)))
        except ValueError as exc:
            raise ValueError(f"COCO image {i}: {exc}") from exc
        seen = set()
        for word, category, position, n_tokens in found:
            if next_id in (1281, 27218):
                next_id += 8 if next_id == 1281 else 6
            row_id = next_id
            next_id += 1
            if category in seen:
                continue
            seen.add(category)
            yield dict(
                row_id=row_id,
                image_id=i,
                position=position,
                n_tokens=n_tokens,
                occurrence=1,
                token_id=tokens[position - 1],
                category=category,
                word=word,
                hallucinated=int(category not in truth[i]),
                split=image["split"],
            )


def rebuild(args):
    images = manifest()
    if args.verify_images:
        for row in images.values():
            image_path(args.data_root, row)
        print(f"Verified {len(images)} original JPEG files.", flush=True)
    if args.images_only:
        return
    from tokenizers import Tokenizer

    if args.output.resolve().is_relative_to(REFERENCE.resolve()):
        raise ValueError("Choose an output outside the frozen reference directory")
    records = read_captions(args.captions, images)
    tokenizer = Tokenizer.from_file(str(args.model_path / "tokenizer.json"))
    print("Loading COCO instance and caption annotations...", flush=True)
    truth = ground_truth(args.data_root, images)
    print("Aligning words to the original caption tokens...", flush=True)
    rows = list(mention_rows(records, images, tokenizer, truth))
    if args.check_reference:
        with (REFERENCE / "mentions.csv").open(encoding="utf-8", newline="") as source:
            reference = list(csv.DictReader(source))
        if len(rows) != len(reference):
            raise ValueError(f"Expected {len(reference)} first mentions, got {len(rows)}")
        for j, (row, expected) in enumerate(zip(rows, reference, strict=True)):
            if {k: str(v) for k, v in row.items()} != expected:
                raise ValueError(f"Mismatch on CSV row {j+2}: {row} != {expected}")
        print(f"All {len(rows)} first mentions match the reference.", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", dir=args.output.parent, encoding="utf-8", newline="", delete=False
    ) as f:
        tmp = Path(f.name)
        writer = csv.DictWriter(f, COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, args.output)
    binding = {"captions_sha256": sha256(args.captions), "mentions_sha256": sha256(args.output)}
    args.output.with_suffix(".pair.json").write_text(
        json.dumps(binding, indent=2) + "\n", encoding="utf-8"
    )
    print(dict(Counter((row["split"], row["hallucinated"]) for row in rows)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        required=True,
        help="COCO directory with annotations or the two original archives",
    )
    parser.add_argument("--model-path", type=Path, help="Local LLaVA directory with tokenizer.json")
    parser.add_argument("--captions", type=Path, default=REFERENCE / "captions.json.gz")
    parser.add_argument("--output", type=Path, default=Path("outputs/mentions.csv"))
    parser.add_argument("--check-reference", action="store_true")
    parser.add_argument("--verify-images", action="store_true")
    parser.add_argument(
        "--images-only", action="store_true", help="Verify all source JPEGs and exit"
    )
    args = parser.parse_args()
    if args.images_only:
        args.verify_images = True
    elif args.model_path is None:
        parser.error("--model-path is required for alignment")
    rebuild(args)


if __name__ == "__main__":
    main()
