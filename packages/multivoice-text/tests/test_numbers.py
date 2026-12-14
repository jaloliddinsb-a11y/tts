import pytest

from multivoice_text.errors import NumberFormatError, NumberRangeError
from multivoice_text.languages.tg.numbers import (
    decimal_to_words,
    digits_to_words,
    join_with_and,
    number_to_words,
    ordinal_to_words,
)


@pytest.mark.parametrize(
    ("n", "expected"),
    [
        (0, "сифр"),
        (1, "як"),
        (2, "ду"),
        (3, "се"),
        (4, "чор"),
        (5, "панҷ"),
        (6, "шаш"),
        (7, "ҳафт"),
        (8, "ҳашт"),
        (9, "нӯҳ"),
        (10, "даҳ"),
        (11, "ёздаҳ"),
        (12, "дувоздаҳ"),
        (13, "сенздаҳ"),
        (14, "чордаҳ"),
        (15, "понздаҳ"),
        (16, "шонздаҳ"),
        (17, "ҳабдаҳ"),
        (18, "ҳаждаҳ"),
        (19, "нуздаҳ"),
        (20, "бист"),
        (21, "бисту як"),
        (26, "бисту шаш"),
        (30, "сӣ"),
        (31, "сию як"),
        (40, "чил"),
        (50, "панҷоҳ"),
        (60, "шаст"),
        (70, "ҳафтод"),
        (80, "ҳаштод"),
        (90, "навад"),
        (99, "наваду нӯҳ"),
        (100, "сад"),
        (101, "саду як"),
        (110, "саду даҳ"),
        (115, "саду понздаҳ"),
        (200, "дусад"),
        (201, "дусаду як"),
        (300, "сесад"),
        (999, "нӯҳсаду наваду нӯҳ"),
        (1000, "як ҳазор"),
        (1001, "як ҳазору як"),
        (2026, "ду ҳазору бисту шаш"),
        (10000, "даҳ ҳазор"),
        (100000, "сад ҳазор"),
        (999999, "нӯҳсаду наваду нӯҳ ҳазору нӯҳсаду наваду нӯҳ"),
        (1000000, "як миллион"),
        (2000000, "ду миллион"),
        (1000001, "як миллиону як"),
        (1000000000, "як миллиард"),
        (
            999999999999,
            "нӯҳсаду наваду нӯҳ миллиарду нӯҳсаду наваду нӯҳ миллиону "
            "нӯҳсаду наваду нӯҳ ҳазору нӯҳсаду наваду нӯҳ",
        ),
        (-5, "минус панҷ"),
        (-2026, "минус ду ҳазору бисту шаш"),
    ],
)
def test_number_to_words(n: int, expected: str) -> None:
    assert number_to_words(n) == expected


@pytest.mark.parametrize("n", [10**12, -(10**12), 10**15])
def test_number_out_of_range(n: int) -> None:
    with pytest.raises(NumberRangeError):
        number_to_words(n)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("15,5", "понздаҳ бутуну панҷ даҳум"),
        ("0,5", "сифр бутуну панҷ даҳум"),
        ("15,50", "понздаҳ бутуну панҷоҳ садум"),
        ("2,25", "ду бутуну бисту панҷ садум"),
        ("15.5", "понздаҳ бутуну панҷ даҳум"),
        ("1,000", "як бутуну сифр ҳазорум"),
        ("1,234", "як бутуну дусаду сию чор ҳазорум"),
        ("3,141", "се бутуну саду чилу як ҳазорум"),
        ("3,14159", "се бутуну як чор як панҷ нӯҳ"),
        ("0,1234567", "сифр бутуну як ду се чор панҷ шаш ҳафт"),
    ],
)
def test_decimal_to_words(value: str, expected: str) -> None:
    assert decimal_to_words(value) == expected


@pytest.mark.parametrize("value", ["abc", "15", "15,", ",5"])
def test_decimal_format_errors(value: str) -> None:
    with pytest.raises(NumberFormatError):
        decimal_to_words(value)


@pytest.mark.parametrize(
    ("n", "expected"),
    [
        (1, "якум"),
        (2, "дуюм"),
        (3, "сеюм"),
        (4, "чорум"),
        (5, "панҷум"),
        (10, "даҳум"),
        (14, "чордаҳум"),
        (20, "бистум"),
        (21, "бисту якум"),
        (30, "сиюм"),
        (100, "садум"),
        (1000, "ҳазорум"),
        (2026, "ду ҳазору бисту шашум"),
    ],
)
def test_ordinal_to_words(n: int, expected: str) -> None:
    assert ordinal_to_words(n) == expected


def test_ordinal_out_of_range() -> None:
    with pytest.raises(NumberRangeError):
        ordinal_to_words(10**12)


@pytest.mark.parametrize(
    ("digits", "expected"),
    [
        ("007", "сифр сифр ҳафт"),
        ("5", "панҷ"),
        ("", ""),
    ],
)
def test_digits_to_words(digits: str, expected: str) -> None:
    assert digits_to_words(digits) == expected


@pytest.mark.parametrize(
    ("left", "right", "expected"),
    [
        ("сӣ", "як", "сию як"),
        ("сомонӣ", "панҷоҳ дирам", "сомонию панҷоҳ дирам"),
        ("бист", "як", "бисту як"),
        ("панҷоҳ", "як", "панҷоҳу як"),
    ],
)
def test_join_with_and(left: str, right: str, expected: str) -> None:
    assert join_with_and(left, right) == expected
