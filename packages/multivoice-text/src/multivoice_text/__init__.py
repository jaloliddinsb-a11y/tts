"""Multilingual text frontend for MultiVoice (Tajik first)."""

from multivoice_text.base import LanguagePack, LexiconEntry
from multivoice_text.errors import (
    LexiconError,
    MultivoiceTextError,
    NumberFormatError,
    NumberRangeError,
    UnknownLanguageError,
)
from multivoice_text.pipeline import Frontend, FrontendResult, explain, normalize, phonemize
from multivoice_text.registry import available_languages, get_language

__version__ = "0.0.1"

__all__ = [
    "Frontend",
    "FrontendResult",
    "LanguagePack",
    "LexiconEntry",
    "LexiconError",
    "MultivoiceTextError",
    "NumberFormatError",
    "NumberRangeError",
    "UnknownLanguageError",
    "__version__",
    "available_languages",
    "explain",
    "get_language",
    "normalize",
    "phonemize",
]
