"""Language-agnostic interfaces shared by all language packs."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class LexiconEntry:
    """One pronunciation lexicon entry.

    Attributes:
        phonemes: IPA symbols from the shared inventory.
        stress_index: 0-based index of the stressed vowel within phonemes,
            or None when the entry carries no stress information.
        source: Provenance: native-speaker, community, or publication.
        notes: Free text; citations for publications, loanword notes.
    """

    phonemes: tuple[str, ...]
    stress_index: int | None
    source: str
    notes: str


class LanguagePack(Protocol):
    """Interface every language pack implements.

    Attributes:
        code: BCP 47 language tag (for example ``tg``).
        lexicon: Pronunciation lexicon keyed by written word form.
    """

    code: str
    lexicon: Mapping[str, LexiconEntry]

    def normalize(self, text: str) -> str:
        """Normalize raw text into spoken form (numbers, money, abbreviations)."""
        ...

    def phonemize(self, text: str) -> list[list[str]]:
        """Return per-word lists of IPA phonemes for already-normalized text.

        Implementations expect the spoken-form output of ``normalize`` and
        do not expand numbers, dates, or money themselves; callers with raw
        text use ``Frontend.process`` or the module-level ``phonemize``.
        """
        ...

    def stress_index(self, word: str) -> int:
        """Return the stressed vowel index for a word, or -1 if it has no vowel."""
        ...
