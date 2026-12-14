import pytest

from multivoice_text import Frontend, UnknownLanguageError, available_languages, get_language


def test_tajik_registered() -> None:
    pack = get_language("tg")
    assert pack.code == "tg"
    assert pack.normalize("15") == "понздаҳ"
    assert pack.phonemize("салом") == [["s", "a", "l", "ɔ", "m"]]
    assert pack.stress_index("китоб") == 3


def test_available_languages() -> None:
    assert available_languages() == ["tg"]


def test_unknown_language_clear_error() -> None:
    with pytest.raises(UnknownLanguageError, match="xx"):
        get_language("xx")


def test_frontend_unknown_language() -> None:
    with pytest.raises(UnknownLanguageError, match="zz"):
        Frontend("zz")


def test_error_lists_available() -> None:
    with pytest.raises(UnknownLanguageError, match="tg"):
        get_language("xx")
