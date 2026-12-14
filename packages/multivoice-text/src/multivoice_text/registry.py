"""Registry of language packs; adding a language registers a pack here."""

from collections.abc import Callable

from multivoice_text.base import LanguagePack
from multivoice_text.errors import UnknownLanguageError
from multivoice_text.languages.tg import TajikPack

_PACKS: dict[str, Callable[[], LanguagePack]] = {"tg": TajikPack}


def get_language(code: str) -> LanguagePack:
    """Return a fresh language pack for a BCP 47 code.

    Args:
        code: Language tag, e.g. ``tg``.

    Returns:
        The registered language pack.

    Raises:
        UnknownLanguageError: If no pack is registered for the code.
    """
    factory = _PACKS.get(code)
    if factory is None:
        available = ", ".join(available_languages())
        raise UnknownLanguageError(f"unknown language {code!r}; available languages: {available}")
    return factory()


def available_languages() -> list[str]:
    """Return the registered language codes, sorted."""
    return sorted(_PACKS)
