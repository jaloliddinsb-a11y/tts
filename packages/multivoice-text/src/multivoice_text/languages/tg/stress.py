"""Stress assignment for Tajik words.

Default stress is on the last vowel. Exceptions, in priority order:
an explicit «+» marker, a lexicon override, verbal prefixes ме-/на-/би-
(stress on the prefix), and enclitics (-ам, -ат, -аш, -ем, -ед, -анд,
-ро, -у/-ю, izofa -и/-йи) which leave stress on the stem only when the
stem is a lexicon word and the whole word is not; otherwise the word
keeps final-syllable stress. Derivational -ӣ is stressed and is never
stripped as an enclitic. Prefix and enclitic behavior needs
native-speaker review.
"""

from collections.abc import Mapping

from multivoice_text.languages.tg.phonemes import (
    VOWEL_LETTERS,
    VOWEL_PHONEMES,
    phonemize_word,
)

ENCLITICS: tuple[str, ...] = (
    "ро",
    "ам",
    "ат",
    "аш",
    "ем",
    "ед",
    "анд",
    "йи",
    "и",
    "у",
    "ю",
)
VERBAL_PREFIXES: tuple[str, ...] = ("ме", "на", "би")


def _vowel_positions(phonemes: list[str]) -> list[int]:
    return [index for index, phoneme in enumerate(phonemes) if phoneme in VOWEL_PHONEMES]


def _marked_stress(word: str) -> int:
    marker = word.index("+")
    vowels_before = sum(1 for char in word[:marker] if char in VOWEL_LETTERS)
    vowels = _vowel_positions(phonemize_word(word))
    if not vowels:
        return -1
    if vowels_before == 0:
        return vowels[-1]
    return vowels[min(vowels_before, len(vowels)) - 1]


def stress_index(word: str, lexicon: Mapping[str, int] | None = None) -> int:
    """Return the stressed vowel index of a word.

    An enclitic is stripped only when the remaining stem is in the
    lexicon and the whole word is not, so words like «муҳаббат»,
    «иродат» and «мактабӣ» keep the default final-syllable stress.

    Args:
        word: One written word, optionally with a «+» stress marker.
        lexicon: Optional word-to-stress-index overrides (lowercased keys).

    Returns:
        0-based index of the stressed vowel within the word's phoneme
        list, or -1 when the word has no vowel.
    """
    lowered = word.lower()
    if "+" in lowered:
        return _marked_stress(lowered)
    if lexicon is not None and lowered in lexicon:
        return lexicon[lowered]
    vowels = _vowel_positions(phonemize_word(lowered))
    if not vowels:
        return -1
    for prefix in VERBAL_PREFIXES:
        if lowered.startswith(prefix) and len(lowered) >= len(prefix) + 3:
            return vowels[0]
    if lexicon is not None:
        for suffix in ENCLITICS:
            if lowered.endswith(suffix) and len(lowered) - len(suffix) >= 2:
                stem = lowered[: -len(suffix)]
                if stem not in lexicon:
                    continue
                stem_vowels = _vowel_positions(phonemize_word(stem))
                if stem_vowels:
                    return stem_vowels[-1]
    return vowels[-1]
