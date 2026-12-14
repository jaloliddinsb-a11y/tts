"""Character normalization for Tajik Cyrillic input."""

import re
import unicodedata

LATIN_LOOKALIKES: dict[str, str] = {
    "a": "а",
    "c": "с",
    "e": "е",
    "o": "о",
    "p": "р",
    "x": "х",
    "y": "у",
    "A": "А",
    "B": "В",
    "C": "С",
    "E": "Е",
    "H": "Н",
    "K": "К",
    "M": "М",
    "O": "О",
    "P": "Р",
    "T": "Т",
    "X": "Х",
    "Y": "У",
}

_LETTER_RUN = re.compile(r"[^\W\d_]+")


def _is_cyrillic(char: str) -> bool:
    return "Ѐ" <= char <= "ӿ"


def _fix_run(match: re.Match[str]) -> str:
    word = match.group(0)
    if not any(_is_cyrillic(char) for char in word):
        return word
    return "".join(LATIN_LOOKALIKES.get(char, char) for char in word)


def normalize_chars(text: str) -> str:
    """NFC-normalize text and map Latin look-alikes inside Cyrillic words.

    The ambiguous Russian substitutes (и→ӣ, у→ӯ, х→ҳ, ч→ҷ, к→қ, г→ғ) are
    never applied here; they require lexicon or language-model confirmation.
    Ukrainian і and ї are deliberately left untouched: they are valid
    Ukrainian letters, not substitutes for Tajik и/ӣ.

    Args:
        text: Raw input text.

    Returns:
        NFC-normalized text with Latin look-alikes fixed in Cyrillic words.
    """
    return _LETTER_RUN.sub(_fix_run, unicodedata.normalize("NFC", text))
