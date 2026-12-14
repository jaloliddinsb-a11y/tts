"""Loader and validation for the community pronunciation lexicon.

Format (five tab-separated columns, see docs/how-to/add-pronunciation.md):
word, phonemes (space-separated IPA), stress_index (empty allowed),
source (native-speaker / community / publication), notes.
"""

import unicodedata
from pathlib import Path

from multivoice_text.base import LexiconEntry
from multivoice_text.errors import LexiconError
from multivoice_text.languages.tg.phonemes import INVENTORY, VOWEL_PHONEMES

SOURCES = frozenset({"native-speaker", "community", "publication"})


def default_lexicon_path() -> Path:
    """Return the path of the bundled Tajik lexicon."""
    return Path(__file__).parent / "data" / "lexicon.tsv"


def load_lexicon(path: Path) -> dict[str, LexiconEntry]:
    """Load and validate a TSV lexicon.

    Args:
        path: Path to the TSV file. Blank lines and # comments are skipped.

    Returns:
        Entries keyed by NFC-normalized written word form.

    Raises:
        LexiconError: On any malformed entry; the message names the line.
    """
    entries: dict[str, LexiconEntry] = {}
    lines = path.read_text(encoding="utf-8").splitlines()
    for number, line in enumerate(lines, start=1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        fields = line.split("\t")
        if len(fields) != 5:
            raise LexiconError(
                f"{path.name}: line {number}: expected 5 tab-separated columns, got {len(fields)}"
            )
        word, phoneme_text, stress_text, source, notes = (field.strip() for field in fields)
        word = unicodedata.normalize("NFC", word)
        if not word:
            raise LexiconError(f"{path.name}: line {number}: empty word")
        if word in entries:
            raise LexiconError(f"{path.name}: line {number}: duplicate word {word!r}")
        phonemes = tuple(phoneme_text.split())
        if not phonemes:
            raise LexiconError(f"{path.name}: line {number}: empty phonemes for {word!r}")
        for symbol in phonemes:
            if symbol not in INVENTORY:
                raise LexiconError(
                    f"{path.name}: line {number}: unknown phoneme {symbol!r} for {word!r}"
                )
        stress: int | None = None
        if stress_text:
            try:
                stress = int(stress_text)
            except ValueError:
                raise LexiconError(
                    f"{path.name}: line {number}: stress_index {stress_text!r} is not an integer"
                ) from None
            if not 0 <= stress < len(phonemes) or phonemes[stress] not in VOWEL_PHONEMES:
                raise LexiconError(
                    f"{path.name}: line {number}: stress_index {stress} must point "
                    f"at a vowel phoneme of {word!r}"
                )
        if source not in SOURCES:
            raise LexiconError(
                f"{path.name}: line {number}: source {source!r} must be one of "
                f"{', '.join(sorted(SOURCES))}"
            )
        entries[word] = LexiconEntry(
            phonemes=phonemes, stress_index=stress, source=source, notes=notes
        )
    return entries
