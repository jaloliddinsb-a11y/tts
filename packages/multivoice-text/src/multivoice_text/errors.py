"""Exception types for the text frontend."""


class MultivoiceTextError(Exception):
    """Base error for all multivoice-text failures."""


class UnknownLanguageError(MultivoiceTextError):
    """Raised when no language pack is registered for a code."""


class LexiconError(MultivoiceTextError):
    """Raised when a lexicon file is malformed; messages name the line."""


class NumberRangeError(MultivoiceTextError):
    """Raised when a number is outside the supported range."""


class NumberFormatError(MultivoiceTextError):
    """Raised when a numeric string cannot be parsed."""
