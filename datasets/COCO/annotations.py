"""COCO instance and caption union used by the original PAS run.

Vocabulary and CHAIR word-merging rules adapted from PAS src/pas/evaluate/chair.py
(© 2026 Triad National Security, LLC, BSD-3-Clause, see LICENSE.PAS), which
credits SPIN at 34c0565c9bda5ee46a39c9be90e584605e22c72c.
"""

import json
from contextlib import contextmanager
from pathlib import Path
from zipfile import ZipFile

from . import BASE


def lexicon():
    synonyms = {}
    for line in (BASE / "chair_synonyms.txt").read_text(encoding="utf-8").splitlines():
        terms = line.strip().split(", ")
        synonyms.update(dict.fromkeys(terms, terms[0]))
    if len(set(synonyms.values())) != 80:
        raise ValueError("The CHAIR synonym table must cover 80 COCO categories")
    return synonyms


# Keep the original list, including phrases that consume two words without
# matching a category. Expanding all multi-word synonyms changes the protocol.
_COMPOUNDS = {
    "motor bike",
    "motor cycle",
    "air plane",
    "traffic light",
    "street light",
    "traffic signal",
    "stop light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "suit case",
    "sports ball",
    "baseball bat",
    "baseball glove",
    "tennis racket",
    "wine glass",
    "hot dog",
    "cell phone",
    "mobile phone",
    "teddy bear",
    "hair drier",
    "potted plant",
    "laptop computer",
    "stove top oven",
    "home plate",
    "train track",
}
_RULES = {term: term for term in _COMPOUNDS}
_RULES.update(
    {
        f"{age} {animal}": animal
        for age in ("baby", "adult")
        for animal in "bird cat dog horse sheep cow elephant bear zebra giraffe animal cub".split()
    }
)
_RULES.update(
    {
        "passenger jet": "jet",
        "passenger train": "train",
        "bow tie": "tie",
        "toilet seat": "toilet",
        "wine glas": "wine glass",
    }
)
_SYNONYMS = lexicon()


def merged_names(words, lemmas):
    """Yield (surface word or compound, canonical category) in caption order."""
    index = 0
    while index < len(words):
        pair = " ".join(lemmas[index : index + 2])
        if pair in _RULES:
            term = _RULES[pair]
            surface = " ".join(words[index : index + 2])
            index += 2
        else:
            term = lemmas[index]
            surface = words[index]
            index += 1
        if term in _SYNONYMS:
            yield surface, _SYNONYMS[term]


def names(caption):
    import nltk
    from nltk.stem import WordNetLemmatizer

    words = nltk.word_tokenize(caption.lower())
    lemmatizer = WordNetLemmatizer()
    parts_of_speech = {"J": "a", "V": "v", "R": "r"}
    lemmas = [
        lemmatizer.lemmatize(word, pos=parts_of_speech.get(tag[0], "n"))
        for word, tag in nltk.pos_tag(words)
    ]
    return merged_names(words, lemmas)


@contextmanager
def open_annotation(root, stem):
    """Allow the official ZIPs or the corresponding extracted JSON files."""
    local = Path(root) / "annotations" / (stem + ".json")
    archive = Path(root) / f"annotations_trainval{stem[-4:]}.zip"
    if local.is_file():
        with local.open("rb") as stream:
            yield stream
    elif archive.is_file():
        with ZipFile(archive) as zf, zf.open(f"annotations/{stem}.json") as stream:
            yield stream
    else:
        raise FileNotFoundError(f"Provide {local} or {archive}")


def ground_truth(data_root, image_ids):
    """Stream the 2017 masks and combine their classes with val2014 captions."""
    import ijson

    truth = {i: set() for i in image_ids}
    with open_annotation(data_root, "instances_val2017") as stream:
        categories = {c["id"]: _SYNONYMS[c["name"]] for c in json.load(stream)["categories"]}
    if len(categories) != 80:
        raise ValueError("Missing instance categories")
    for stem in ("instances_val2017", "instances_train2017"):
        with open_annotation(data_root, stem) as stream:
            for row in ijson.items(stream, "annotations.item", use_float=True):
                i = row["image_id"]
                if i in truth:
                    truth[i].add(categories[row["category_id"]])
    counts = dict.fromkeys(truth, 0)
    with open_annotation(data_root, "captions_val2014") as stream:
        for row in ijson.items(stream, "annotations.item"):
            i = row["image_id"]
            if i in truth:
                counts[i] += 1
                truth[i].update(cat for _, cat in names(row["caption"]))
    if any(n < 5 for n in counts.values()):
        raise ValueError("Missing one or more COCO val2014 reference captions")
    return truth
