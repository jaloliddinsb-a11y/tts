"""Frontend pipeline: normalize, phonemize, stress, and explain."""

from dataclasses import dataclass

from multivoice_text.base import LanguagePack
from multivoice_text.languages.tg.phonemes import WORD_RE
from multivoice_text.registry import get_language


@dataclass(frozen=True)
class FrontendResult:
    """Processed text with per-word phonemes and stress.

    Attributes:
        text: Normalized spoken-form text.
        words: Written words of the normalized text, in order.
        phonemes: Per-word IPA phoneme lists.
        stress: Per-word stressed vowel index (-1 when a word has no vowel).
    """

    text: str
    words: list[str]
    phonemes: list[list[str]]
    stress: list[int]


class Frontend:
    """Text frontend for one language (Tajik by default)."""

    def __init__(self, language: str = "tg") -> None:
        """Resolve the language pack for the given BCP 47 tag."""
        self.language = language
        self._pack: LanguagePack = get_language(language)

    def process(self, text: str) -> FrontendResult:
        """Normalize text and produce words, phonemes, and stress.

        Args:
            text: Raw input text.

        Returns:
            The full frontend result for the input.
        """
        normalized = self._pack.normalize(text)
        words = WORD_RE.findall(normalized)
        phonemes = self._pack.phonemize(normalized)
        stress = [self._pack.stress_index(word) for word in words]
        return FrontendResult(text=normalized, words=words, phonemes=phonemes, stress=stress)

    def explain(self, text: str) -> str:
        """Return a per-token trace for debugging.

        Args:
            text: Raw input text.

        Returns:
            A deterministic multi-line trace: normalization result and,
            per word, phonemes, stress index, and lexicon-vs-rules origin.
        """
        result = self.process(text)
        lines = [f"input: {text}", f"normalized: {result.text}"]
        for word, phonemes, stress in zip(
            result.words, result.phonemes, result.stress, strict=True
        ):
            clean = word.replace("+", "").lower()
            origin = "lexicon" if clean in self._pack.lexicon else "rules"
            lines.append(f"{word}: {' '.join(phonemes)} | stress={stress} | {origin}")
        return "\n".join(lines)


def normalize(text: str, language: str = "tg") -> str:
    """Normalize text with the given language pack."""
    return get_language(language).normalize(text)


def phonemize(text: str, language: str = "tg") -> list[list[str]]:
    """Normalize text, then return per-word IPA phonemes.

    Args:
        text: Raw input text; numbers, dates, money, and units are expanded
            before phonemization, exactly as in ``Frontend.process``.
        language: BCP 47 language tag.

    Returns:
        One phoneme list per word of the normalized text, in order.
    """
    return Frontend(language).process(text).phonemes


def explain(text: str, language: str = "tg") -> str:
    """Return the frontend trace for text in the given language."""
    return Frontend(language).explain(text)
