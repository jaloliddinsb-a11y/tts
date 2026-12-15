"""Phoneme vocabulary built from the language pack inventory.

Torch-free. Special tokens: ``<pad>`` (batch padding), ``<filler>``
(length handling in the flow model), ``<space>`` (word boundary). The
phoneme inventory comes from the language pack, so the vocabulary is
reproducible from the language tag alone; it is also stored in every
checkpoint so resume never depends on inventory drift.
"""

from collections.abc import Sequence
from typing import Self

from multivoice_models.errors import ConfigError, DataError
from multivoice_text import Frontend
from multivoice_text.languages.tg.phonemes import INVENTORY

PAD_TOKEN = "<pad>"
FILLER_TOKEN = "<filler>"
SPACE_TOKEN = "<space>"


class Vocab:
    """Token-to-id mapping over special tokens plus the phoneme inventory."""

    def __init__(self, tokens: Sequence[str]) -> None:
        """Build the mapping and validate uniqueness and special tokens.

        Args:
            tokens: Ordered token list; must contain the three special tokens.

        Raises:
            ConfigError: On duplicates or missing special tokens.
        """
        self.tokens = list(tokens)
        if len(set(self.tokens)) != len(self.tokens):
            raise ConfigError("vocabulary tokens must be unique")
        for special in (PAD_TOKEN, FILLER_TOKEN, SPACE_TOKEN):
            if special not in self.tokens:
                raise ConfigError(f"vocabulary is missing the special token {special!r}")
        self._stoi = {token: i for i, token in enumerate(self.tokens)}

    @classmethod
    def for_language(cls, language: str = "tg") -> Self:
        """Return the default vocabulary for a language tag.

        Args:
            language: BCP 47 tag; only ``tg`` has an inventory today.

        Returns:
            Special tokens followed by the sorted Tajik IPA inventory.

        Raises:
            ConfigError: If the language has no inventory in this repo yet.
        """
        if language != "tg":
            raise ConfigError(f"no phoneme inventory for language {language!r} yet (tg only)")
        return cls([PAD_TOKEN, FILLER_TOKEN, SPACE_TOKEN, *sorted(INVENTORY)])

    @property
    def size(self) -> int:
        """Number of tokens."""
        return len(self.tokens)

    @property
    def pad_id(self) -> int:
        """Id of the padding token."""
        return self._stoi[PAD_TOKEN]

    @property
    def filler_id(self) -> int:
        """Id of the filler token."""
        return self._stoi[FILLER_TOKEN]

    def encode_phonemes(self, phonemes: Sequence[str]) -> list[int]:
        """Map phonemes to ids.

        Args:
            phonemes: IPA phonemes from the language pack inventory.

        Returns:
            Token ids, non-empty.

        Raises:
            DataError: On unknown phonemes or an empty sequence.
        """
        if not phonemes:
            raise DataError("cannot encode an empty phoneme sequence")
        ids: list[int] = []
        for phoneme in phonemes:
            if phoneme not in self._stoi:
                raise DataError(f"phoneme {phoneme!r} is not in the vocabulary")
            ids.append(self._stoi[phoneme])
        return ids

    def encode_text(self, text: str, frontend: Frontend) -> list[int]:
        """Normalize and phonemize text, then map to ids with word boundaries.

        Args:
            text: Raw input text in the frontend's language.
            frontend: The language frontend (``Frontend("tg")``).

        Returns:
            Token ids with ``<space>`` between words, non-empty.

        Raises:
            DataError: If the text produces no phonemes.
        """
        result = frontend.process(text)
        phonemes: list[str] = []
        for word in result.phonemes:
            if phonemes:
                phonemes.append(SPACE_TOKEN)
            phonemes.extend(word)
        return self.encode_phonemes(phonemes)
