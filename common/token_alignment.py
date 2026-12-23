"""Map ordered surface mentions to the original LLaVA SentencePiece tokens."""

import re
from bisect import bisect_right
from itertools import accumulate


def spans(tokens, tokenizer, mentions):
    """Yield surface, category, one-based start and width, including repetitions.

    Convert the original piece IDs to strings directly. Independently encoding the
    surface form would lose context-dependent tokenization and punctuation.
    """
    pieces = [tokenizer.id_to_token(t) for t in tokens]
    if not all(pieces):
        raise ValueError("Caption contains a token absent from tokenizer.json")
    text = "".join(pieces)
    boundaries = list(accumulate(map(len, pieces), initial=0))
    cursor = 0
    for word, category in mentions:
        pattern = r"\b" + re.escape(word.replace(" ", "▁")) + r"\b"
        match = re.compile(pattern, re.IGNORECASE).search(text, pos=cursor)
        if match is None:
            raise ValueError(f"Unaligned surface {word!r} after character {cursor}")
        a = bisect_right(boundaries, match.start()) - 1
        b = bisect_right(boundaries, match.end() - 1)
        cursor = match.end()
        yield word, category, a + 1, b - a
