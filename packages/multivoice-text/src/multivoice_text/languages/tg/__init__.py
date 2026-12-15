"""Tajik language pack (tg): the first MultiVoice language."""

from collections.abc import Mapping

from multivoice_text.base import LexiconEntry
from multivoice_text.languages.tg.lexicon import default_lexicon_path, load_lexicon
from multivoice_text.languages.tg.normalize import normalize
from multivoice_text.languages.tg.phonemes import WORD_RE, phonemize_word
from multivoice_text.languages.tg.stress import stress_index as _stress_index


class TajikPack:
    """Tajik frontend: rules plus the community lexicon.

    Attributes:
        code: BCP 47 tag, always ``tg``.
        lexicon: Loaded pronunciation lexicon keyed by written word form.
    """

    code = "tg"

    def __init__(self) -> None:
        """Load the bundled lexicon and its stress overrides."""
        self.lexicon: Mapping[str, LexiconEntry] = load_lexicon(default_lexicon_path())
        self._stress_overrides: dict[str, int] = {
            word.lower(): entry.stress_index
            for word, entry in self.lexicon.items()
            if entry.stress_index is not None
        }

    def normalize(self, text: str) -> str:
        """Normalize raw Tajik text into spoken form."""
        return normalize(text)

    def phonemize(self, text: str) -> list[list[str]]:
        """Phonemize normalized text; lexicon entries override the rules."""
        result: list[list[str]] = []
        for word in WORD_RE.findall(text):
            entry = self.lexicon.get(word.replace("+", "").lower())
            if entry is not None:
                result.append(list(entry.phonemes))
            else:
                result.append(phonemize_word(word))
        return result

    def stress_index(self, word: str) -> int:
        """Return the stressed vowel index, applying lexicon overrides."""
        return _stress_index(word, self._stress_overrides)


__all__ = ["TajikPack"]
