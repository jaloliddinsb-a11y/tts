"""Letter-to-phoneme rules and the shared IPA inventory for Tajik.

The inventory follows docs/explanation/tajik-text-frontend.md: ӣ and ӯ
are stress hints over /i/ and /u/, ъ is a glottal stop, and е is iotated
word-initially, after vowels, and after ъ. Multi-symbol phonemes (tʃ,
dʒ, jɔ, ju, ja, je, ts, ɕː) are single elements of the phoneme list.
"""

import re

LETTER_TO_IPA: dict[str, str] = {
    "а": "a",
    "б": "b",
    "в": "v",
    "г": "ɡ",
    "ғ": "ʁ",
    "д": "d",
    "е": "e",
    "ё": "jɔ",
    "ж": "ʒ",
    "з": "z",
    "и": "i",
    "ӣ": "i",
    "й": "j",
    "к": "k",
    "қ": "q",
    "л": "l",
    "м": "m",
    "н": "n",
    "о": "ɔ",
    "п": "p",
    "р": "r",
    "с": "s",
    "т": "t",
    "у": "u",
    "ӯ": "u",
    "ф": "f",
    "х": "x",
    "ҳ": "h",
    "ч": "tʃ",
    "ҷ": "dʒ",
    "ш": "ʃ",
    "ъ": "ʔ",
    "э": "e",
    "ю": "ju",
    "я": "ja",
    "ц": "ts",
    "щ": "ɕː",
    "ы": "ɨ",
    "ь": "",
}

VOWEL_LETTERS = frozenset("аеёиӣоуӯэюя")
VOWEL_PHONEMES = frozenset({"a", "e", "i", "u", "ɔ", "ɨ", "je", "jɔ", "ju", "ja"})
INVENTORY = (frozenset(LETTER_TO_IPA.values()) | {"je"}) - {""}

WORD_RE = re.compile(r"[^\W\d_]+(?:\+[^\W\d_]+)*")


def phonemize_word(word: str) -> list[str]:
    """Phonemize a single word with the rule-based core.

    Args:
        word: One written word; a «+» stress marker is ignored here.

    Returns:
        The word's IPA phonemes; letters outside the inventory are skipped.
    """
    letters = [char for char in word.lower() if char != "+"]
    result: list[str] = []
    for index, letter in enumerate(letters):
        if letter == "е":
            previous = letters[index - 1] if index else None
            iotated = previous is None or previous in VOWEL_LETTERS or previous == "ъ"
            result.append("je" if iotated else "e")
            continue
        phoneme = LETTER_TO_IPA.get(letter)
        if phoneme:
            result.append(phoneme)
    return result


def phonemize(text: str) -> list[list[str]]:
    """Phonemize text into per-word phoneme lists.

    Args:
        text: Normalized text; words may carry a «+» stress marker.

    Returns:
        One phoneme list per word, in input order.
    """
    return [phonemize_word(word) for word in WORD_RE.findall(text)]
