"""Tajik number-to-words conversion for 0 … 999_999_999_999.

All numeral words live in one dictionary so native speakers can correct
them in a single place. The conjunction is «у» after consonants and «ю»
after vowels, with final «ӣ» shortening to «и» before «ю» (сию як);
both forms need native-speaker review (see the frontend explanation
page).
"""

import re

from multivoice_text.errors import NumberFormatError, NumberRangeError

VOCABULARY: dict[str, str] = {
    "0": "сифр",
    "1": "як",
    "2": "ду",
    "3": "се",
    "4": "чор",
    "5": "панҷ",
    "6": "шаш",
    "7": "ҳафт",
    "8": "ҳашт",
    "9": "нӯҳ",
    "10": "даҳ",
    "11": "ёздаҳ",
    "12": "дувоздаҳ",
    "13": "сенздаҳ",
    "14": "чордаҳ",
    "15": "понздаҳ",
    "16": "шонздаҳ",
    "17": "ҳабдаҳ",
    "18": "ҳаждаҳ",
    "19": "нуздаҳ",
    "20": "бист",
    "30": "сӣ",
    "40": "чил",
    "50": "панҷоҳ",
    "60": "шаст",
    "70": "ҳафтод",
    "80": "ҳаштод",
    "90": "навад",
    "100": "сад",
    "1000": "ҳазор",
    "1000000": "миллион",
    "1000000000": "миллиард",
    "minus": "минус",
    "plus": "плюс",
    "integer_point": "бутун",
    "tenth": "даҳум",
    "hundredth": "садум",
    "thousandth": "ҳазорум",
    "and_after_consonant": "у",
    "and_after_vowel": "ю",
    "ordinal_after_consonant": "ум",
    "ordinal_after_vowel": "юм",
}

_VOWELS = frozenset("аеёиӣоуӯэюя")
_MAX = 999_999_999_999
_DECIMAL_RE = re.compile(r"^(\d{1,12})[.,](\d+)$")
_FRACTION_UNITS = {1: "tenth", 2: "hundredth", 3: "thousandth"}
_ORDINAL_SCALES: dict[int, str] = {
    1000: "1000",
    1_000_000: "1000000",
    1_000_000_000: "1000000000",
}
_SCALES: tuple[tuple[int, str], ...] = (
    (1_000_000_000, "1000000000"),
    (1_000_000, "1000000"),
    (1000, "1000"),
)


def join_with_and(left: str, right: str) -> str:
    """Join two word groups with the Tajik conjunction -у/-ю.

    A final «ӣ» shortens to «и» before «ю» (сӣ + як → сию як,
    сомонӣ + панҷоҳ → сомонию панҷоҳ).

    Args:
        left: Preceding word group.
        right: Following word group.

    Returns:
        The groups joined by «у» after a consonant or «ю» after a vowel.
    """
    if left[-1] in _VOWELS:
        if left.endswith("ӣ"):
            left = left[:-1] + "и"
        return f"{left}{VOCABULARY['and_after_vowel']} {right}"
    return f"{left}{VOCABULARY['and_after_consonant']} {right}"


def _under_thousand(n: int) -> str:
    parts: list[str] = []
    hundreds, rest = divmod(n, 100)
    if hundreds == 1:
        parts.append(VOCABULARY["100"])
    elif hundreds > 1:
        parts.append(VOCABULARY[str(hundreds)] + VOCABULARY["100"])
    if rest:
        if rest < 20:
            word = VOCABULARY[str(rest)]
        else:
            tens, ones = divmod(rest, 10)
            word = VOCABULARY[str(tens * 10)]
            if ones:
                word = join_with_and(word, VOCABULARY[str(ones)])
        parts.append(word)
    if len(parts) == 2:
        return join_with_and(parts[0], parts[1])
    return parts[0]


def number_to_words(n: int) -> str:
    """Convert an integer to spoken Tajik.

    Args:
        n: Integer in -999_999_999_999 … 999_999_999_999.

    Returns:
        The Tajik cardinal reading; negatives are prefixed with «минус».

    Raises:
        NumberRangeError: If n is outside the supported range.
    """
    if not -_MAX <= n <= _MAX:
        raise NumberRangeError(f"number {n} outside the supported range (±{_MAX})")
    if n < 0:
        return f"{VOCABULARY['minus']} {number_to_words(-n)}"
    if n == 0:
        return VOCABULARY["0"]
    parts: list[str] = []
    rest = n
    for value, key in _SCALES:
        count, rest = divmod(rest, value)
        if count:
            parts.append(f"{_under_thousand(count)} {VOCABULARY[key]}")
    if rest:
        parts.append(_under_thousand(rest))
    result = parts[0]
    for part in parts[1:]:
        result = join_with_and(result, part)
    return result


def digits_to_words(digits: str) -> str:
    """Read a digit string one digit at a time (phone groups, fractions).

    Args:
        digits: String of ASCII digits.

    Returns:
        The digit words separated by spaces, e.g. «007» → «сифр сифр ҳафт».
    """
    return " ".join(VOCABULARY[digit] for digit in digits)


def decimal_to_words(value: str) -> str:
    """Convert a decimal string with a comma or dot separator.

    One to three fractional digits are read as a fraction with a unit
    (даҳум, садум, ҳазорум); more than three are read digit by digit
    after «бутуну» (a project convention awaiting native review).

    Args:
        value: Decimal such as «15,5», «15,50», «1,000» or «3,14159».

    Returns:
        The spoken form, e.g. «понздаҳ бутуну панҷ даҳум» or
        «се бутуну як чор як панҷ нӯҳ».

    Raises:
        NumberFormatError: If the string is not a supported decimal.
        NumberRangeError: If the integer part is outside the supported range.
    """
    match = _DECIMAL_RE.match(value.strip())
    if match is None:
        raise NumberFormatError(f"unsupported decimal {value!r}: expected digits[.,]digits")
    whole, fraction = match.groups()
    whole_words = number_to_words(int(whole))
    if len(fraction) > 3:
        joined = join_with_and(VOCABULARY["integer_point"], digits_to_words(fraction))
        return f"{whole_words} {joined}"
    fraction_words = number_to_words(int(fraction))
    joined = join_with_and(VOCABULARY["integer_point"], fraction_words)
    return f"{whole_words} {joined} {VOCABULARY[_FRACTION_UNITS[len(fraction)]]}"


def ordinal_to_words(n: int) -> str:
    """Convert an integer to the spoken Tajik ordinal.

    The suffix agrees with the final sound of the cardinal: -ум after
    consonants (чорум), -юм after vowels (дуюм), with final «ӣ»
    shortening to «и» before -юм (сӣ → сиюм). Exact scale values drop
    the «як» of the cardinal (1000 → ҳазорум, not як ҳазорум). The
    reading of 3 as «сеюм» (vs «севум») is a project convention
    awaiting native review.

    Args:
        n: Integer in -999_999_999_999 … 999_999_999_999.

    Returns:
        The Tajik ordinal reading, e.g. «бисту якум» for 21.

    Raises:
        NumberRangeError: If n is outside the supported range.
    """
    base = VOCABULARY[_ORDINAL_SCALES[n]] if n in _ORDINAL_SCALES else number_to_words(n)
    head, _, last = base.rpartition(" ")
    if last[-1] in _VOWELS:
        if last.endswith("ӣ"):
            last = last[:-1] + "и"
        suffix = VOCABULARY["ordinal_after_vowel"]
    else:
        suffix = VOCABULARY["ordinal_after_consonant"]
    return f"{head} {last}{suffix}" if head else f"{last}{suffix}"
