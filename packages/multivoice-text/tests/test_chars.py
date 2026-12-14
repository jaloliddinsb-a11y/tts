import pytest

from multivoice_text.languages.tg.chars import normalize_chars


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("тоҷики\u0304", "тоҷикӣ"),
        ("ду\u0304ст", "дӯст"),
        ("китoб", "китоб"),
        ("сaлом", "салом"),
        ("телефoн", "телефон"),
        ("СAЛОМ", "САЛОМ"),
        ("salom", "salom"),
        ("китоби ман", "китоби ман"),
        ("дуст", "дуст"),
        ("хона", "хона"),
        ("чой", "чой"),
        ("калам", "калам"),
        ("гул", "гул"),
        ("київ їжак", "київ їжак"),
        ("", ""),
    ],
)
def test_normalize_chars(raw: str, expected: str) -> None:
    assert normalize_chars(raw) == expected


def test_ambiguous_substitutes_never_converted() -> None:
    text = "и у х ч к г"
    assert normalize_chars(text) == text
