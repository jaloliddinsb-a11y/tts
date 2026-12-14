"""Deterministic text normalization for Tajik.

Expands numbers, dates, times, phones, money (сомонӣ / дирам),
percents, units after numbers, ordinals, and common abbreviations in a
single left-to-right token pass, then collapses whitespace. Pure and
idempotent: normalizing an already-normalized text returns it unchanged,
and the pass is linear in the input length.

Digit grouping rules: space, NBSP (U+00A0) and narrow NBSP (U+202F)
separate groups of exactly three digits («1 000 000» → як миллион), optionally
followed by a decimal part («1 000,50»).
A comma or dot followed by exactly three digits and preceded by one to
three digits without a leading zero is a group separator only when at
least two such groups follow («1,000,000»); a single group («1,000») is
read as a decimal. Fractions a/b with 1 <= a < b <= 10 are read
«аз B A ҳисса»; other fractions stay verbatim. Currency symbols may
precede or follow the amount («$5», «20$»). Version-like tokens — digits
glued to Latin letters and chains of three or more dotted or hyphenated
numbers that are not dates or grouped numbers («v1.2.3», «1.2.3»,
«5-6-7») — stay verbatim with their digits intact. Readings that are
project conventions rather than settled norms are listed in
docs/explanation/tajik-text-frontend.md.
"""

import re
from calendar import monthrange
from collections.abc import Callable

from multivoice_text.errors import NumberRangeError
from multivoice_text.languages.tg.chars import normalize_chars
from multivoice_text.languages.tg.numbers import (
    VOCABULARY,
    decimal_to_words,
    digits_to_words,
    join_with_and,
    number_to_words,
    ordinal_to_words,
)

ABBREVIATIONS: dict[str, str] = {
    "ҶТ": "Ҷумҳурии Тоҷикистон",
    "и.т.": "ва ғайра",
    "и.ғ.": "ва ғайраҳо",
}

UNITS: dict[str, str] = {
    "кг": "килограмм",
    "км": "километр",
    "см": "сантиметр",
    "мм": "миллиметр",
    "м": "метр",
    "г": "грамм",
}

PER_UNITS: dict[str, str] = {"с": "сония", "соат": "соат"}

MONTHS_IZOFA: tuple[str, ...] = (
    "январи",
    "феврали",
    "марти",
    "апрели",
    "майи",
    "июни",
    "июли",
    "августи",
    "сентябри",
    "октябри",
    "ноябри",
    "декабри",
)

_GROUP_SEPARATORS = " \u00a0\u202f"
_SPACE_GROUPED = rf"\d{{1,3}}(?:[{_GROUP_SEPARATORS}]\d{{3}})+(?![{_GROUP_SEPARATORS}]?\d)"
_COMMA_GROUPED = r"[1-9]\d{0,2}(?:[.,]\d{3}){2,}(?![.,]?\d)"
_SPACE_GROUPED_DECIMAL = rf"\d{{1,3}}(?:[{_GROUP_SEPARATORS}]\d{{3}})+[.,]\d+"
_AMOUNT = (
    rf"(?:{_SPACE_GROUPED_DECIMAL}|{_SPACE_GROUPED}|{_COMMA_GROUPED}|\d{{1,12}}[.,]\d+|\d{{1,12}})"
)
_SPACE_GROUPED_FULL = re.compile(rf"^\d{{1,3}}(?:[{_GROUP_SEPARATORS}]\d{{3}})+(?:[.,]\d+)?$")
_COMMA_GROUPED_FULL = re.compile(r"^[1-9]\d{0,2}(?:[.,]\d{3}){2,}$")
_MONEY_DECIMAL_FULL = re.compile(r"^\d{1,12}[.,]\d{1,2}$")
_WORD_RE = re.compile(r"[^\W\d_]+")
_PHONE_SEPARATORS = re.compile(r"[^0-9]+")


def _canonical_amount(amount: str) -> str:
    if _SPACE_GROUPED_FULL.match(amount):
        return re.sub(r"[ \u00a0\u202f]", "", amount)
    if _COMMA_GROUPED_FULL.match(amount):
        return re.sub(r"[.,]", "", amount)
    return amount


def _amount_to_words(amount: str) -> str:
    negative = amount.startswith("-")
    canonical = _canonical_amount(amount[1:] if negative else amount)
    try:
        if "." in canonical or "," in canonical:
            words = decimal_to_words(canonical)
        else:
            words = number_to_words(int(canonical))
    except NumberRangeError:
        return amount
    return f"{VOCABULARY['minus']} {words}" if negative else words


def _date_words(day: int, month: int, year: int) -> str | None:
    if not 1 <= month <= 12 or not 1 <= day <= monthrange(year, month)[1]:
        return None
    return f"{ordinal_to_words(day)}и {MONTHS_IZOFA[month - 1]} соли {number_to_words(year)}"


def _expand_date_dmy(match: re.Match[str], prev_word: str) -> str:
    day, month, year = (int(part) for part in match.group(0).split("."))
    return _date_words(day, month, year) or match.group(0)


def _expand_date_ymd(match: re.Match[str], prev_word: str) -> str:
    year, month, day = (int(part) for part in match.group(0).split("-"))
    return _date_words(day, month, year) or match.group(0)


def _expand_time(match: re.Match[str], prev_word: str) -> str:
    hour, minute = (int(part) for part in match.group(0).split(":"))
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        return match.group(0)
    hour_words = number_to_words(hour)
    if minute == 0:
        if prev_word in {"соати", "соат"}:
            return hour_words
        return f"соати {hour_words}"
    return f"{join_with_and(hour_words, number_to_words(minute))} дақиқа"


def _expand_phone(match: re.Match[str], prev_word: str) -> str:
    token = match.group(0)
    digits = re.sub(r"\D", "", token)
    if not 7 <= len(digits) <= 15:
        return token
    groups = [group for group in _PHONE_SEPARATORS.split(token[1:]) if group]
    readings = [
        digits_to_words(group)
        if (group.startswith("0") and len(group) > 1) or len(group) > 12
        else number_to_words(int(group))
        for group in groups
    ]
    return f"{VOCABULARY['plus']} {' '.join(readings)}"


def _expand_ordinal(match: re.Match[str], prev_word: str) -> str:
    return ordinal_to_words(int(match.group("ordinal_n")))


def _expand_range(match: re.Match[str], prev_word: str) -> str:
    left, right = match.group(0).split("-")
    return f"{number_to_words(int(left))} то {number_to_words(int(right))}"


def _expand_hyphen_word(match: re.Match[str], prev_word: str) -> str:
    number, word = match.group(0).split("-", 1)
    return f"{number_to_words(int(number))} {word}"


def _expand_money(match: re.Match[str], prev_word: str) -> str:
    amount = match.group("money_amount")
    currency = match.group("money_currency")
    negative = amount.startswith("-")
    canonical = _canonical_amount(amount[1:] if negative else amount)
    prefix = f"{VOCABULARY['minus']} " if negative else ""
    if currency == "сомонӣ" and _MONEY_DECIMAL_FULL.match(canonical):
        whole, fraction = re.split(r"[.,]", canonical)
        joined = join_with_and("сомонӣ", f"{number_to_words(int(fraction))} дирам")
        return f"{prefix}{number_to_words(int(whole))} {joined}"
    return f"{prefix}{_amount_to_words(amount)} {currency}"


def _expand_percent(match: re.Match[str], prev_word: str) -> str:
    return f"{_amount_to_words(match.group('percent_amount'))} фоиз"


def _expand_unit_div(match: re.Match[str], prev_word: str) -> str:
    amount = _amount_to_words(match.group("unit_div_amount"))
    unit = UNITS[match.group("unit_div_unit")]
    return f"{amount} {unit} дар {PER_UNITS[match.group('unit_div_per')]}"


def _expand_unit(match: re.Match[str], prev_word: str) -> str:
    return f"{_amount_to_words(match.group('unit_amount'))} {UNITS[match.group('unit_unit')]}"


def _expand_numero(match: re.Match[str], prev_word: str) -> str:
    return f"рақами {_amount_to_words(match.group('numero_amount'))}"


def _expand_dollar(match: re.Match[str], prev_word: str) -> str:
    return f"{_amount_to_words(match.group('dollar_amount'))} доллар"


def _expand_euro(match: re.Match[str], prev_word: str) -> str:
    return f"{_amount_to_words(match.group('euro_amount'))} евро"


def _expand_dollar_post(match: re.Match[str], prev_word: str) -> str:
    return f"{_amount_to_words(match.group('dollar_post_amount'))} доллар"


def _expand_euro_post(match: re.Match[str], prev_word: str) -> str:
    return f"{_amount_to_words(match.group('euro_post_amount'))} евро"


def _expand_fraction(match: re.Match[str], prev_word: str) -> str:
    left, right = match.group(0).split("/")
    if len(left) > 2 or len(right) > 2:
        return match.group(0)
    numerator, denominator = int(left), int(right)
    if not 1 <= numerator < denominator <= 10:
        return match.group(0)
    return f"аз {number_to_words(denominator)} {number_to_words(numerator)} ҳисса"


def _keep_verbatim(match: re.Match[str], prev_word: str) -> str:
    return match.group(0)


def _expand_dotted_chain(match: re.Match[str], prev_word: str) -> str:
    token = match.group(0)
    if _COMMA_GROUPED_FULL.match(token):
        return _amount_to_words(token)
    return token


def _expand_amount(match: re.Match[str], prev_word: str) -> str:
    return _amount_to_words(match.group(0))


def _make_abbr_handler(expansion: str) -> Callable[[re.Match[str], str], str]:
    def handler(match: re.Match[str], prev_word: str) -> str:
        if expansion.startswith("ва ") and prev_word == "ва":
            return expansion[len("ва ") :]
        return expansion

    return handler


_Rule = tuple[str, str, Callable[[re.Match[str], str], str]]
_RULES: list[_Rule] = [
    ("date_dmy", r"(?<!\w)\d{1,2}\.\d{1,2}\.\d{4}(?!\w)(?!\.\d)", _expand_date_dmy),
    ("date_ymd", r"(?<!\w)\d{4}-\d{1,2}-\d{1,2}(?!\w)(?!-\d)", _expand_date_ymd),
    ("time", r"(?<!\w)\d{1,2}:\d{2}(?!\w)", _expand_time),
    ("phone", r"\+[0-9() \t\u00a0\u202f-]*[0-9)]", _expand_phone),
    ("latin_glued", r"[A-Za-z]+\d+(?:[.-]\d+)*", _keep_verbatim),
    ("dotted_chain", r"(?<!\w)\d+(?:\.\d+){2,}(?!\w)", _expand_dotted_chain),
    ("hyphen_chain", r"(?<!\w)\d+(?:-\d+){2,}(?!\w)", _keep_verbatim),
    ("ordinal", r"(?<!\w)(?P<ordinal_n>\d{1,12})-?(?:ум|юм|ӯм)(?!\w)", _expand_ordinal),
    ("range", r"(?<!\w)\d{1,12}-\d{1,12}(?!\w)", _expand_range),
    ("hyphen_word", r"(?<!\w)\d{1,12}-[^\W\d_]+(?!\w)", _expand_hyphen_word),
    (
        "money",
        rf"(?<!\w)(?P<money_amount>-?{_AMOUNT})\s*(?P<money_currency>сомонӣ|дирам)(?!\w)",
        _expand_money,
    ),
    ("percent", rf"(?<!\w)(?P<percent_amount>-?{_AMOUNT})\s*%", _expand_percent),
    (
        "unit_div",
        rf"(?<!\w)(?P<unit_div_amount>-?{_AMOUNT})\s*"
        r"(?P<unit_div_unit>кг|км|см|мм|м|г)/(?P<unit_div_per>соат|с)(?!\w)",
        _expand_unit_div,
    ),
    (
        "unit",
        rf"(?<!\w)(?P<unit_amount>-?{_AMOUNT})\s*(?P<unit_unit>кг|км|см|мм|м|г)(?!\w)",
        _expand_unit,
    ),
    ("fraction", r"(?<!\w)\d+/\d+(?!\w)", _expand_fraction),
    (
        "dollar_post",
        rf"(?<!\w)(?P<dollar_post_amount>{_AMOUNT})\s*\$(?!\w)",
        _expand_dollar_post,
    ),
    ("euro_post", rf"(?<!\w)(?P<euro_post_amount>{_AMOUNT})\s*€(?!\w)", _expand_euro_post),
    ("numero", rf"№\s*(?P<numero_amount>{_AMOUNT})(?!\w)", _expand_numero),
    ("dollar", rf"\$\s*(?P<dollar_amount>{_AMOUNT})(?!\w)", _expand_dollar),
    ("euro", rf"€\s*(?P<euro_amount>{_AMOUNT})(?!\w)", _expand_euro),
    ("amount", rf"(?<!\w)-?{_AMOUNT}(?!\w)", _expand_amount),
]
for _index, _abbr in enumerate(ABBREVIATIONS):
    _RULES.append(
        (
            f"abbr_{_index}",
            rf"(?<!\w){re.escape(_abbr)}(?!\w)",
            _make_abbr_handler(ABBREVIATIONS[_abbr]),
        )
    )
_TOKEN_RE = re.compile("|".join(rf"(?P<{name}>{pattern})" for name, pattern, _ in _RULES))


def normalize(text: str) -> str:
    """Normalize Tajik text into its spoken form.

    Tokens are expanded in one left-to-right pass. Grouping: spaces,
    NBSP and narrow NBSP join groups of exactly three digits; a comma
    or dot before exactly three digits (preceded by 1-3 digits without
    a leading zero) groups only when at least two such groups follow,
    otherwise the number is read as a decimal. A leading «-» at a token
    start is minus; «5-10» is a range and digit-hyphen-suffix forms are
    ordinals or compounds, never minus. Invalid dates and times are
    left as plain text. Fractions a/b with 1 <= a < b <= 10 are read
    «аз B A ҳисса»; currency symbols may follow the amount; digits glued
    to Latin letters and chains of 3+ dotted/hyphenated numbers (other
    than dates or grouped numbers) stay verbatim.

    Args:
        text: Raw text, possibly with digits, dates, times, phones,
            money amounts, percents, units, abbreviations, and keyboard
            substitutes.

    Returns:
        Normalized text with non-word tokens expanded and whitespace
        collapsed. The operation is idempotent and linear-time.
    """
    text = normalize_chars(text)
    pieces: list[str] = []
    last_word = ""
    position = 0
    for match in _TOKEN_RE.finditer(text):
        gap = text[position : match.start()]
        pieces.append(gap)
        gap_words = _WORD_RE.findall(gap)
        if gap_words:
            last_word = gap_words[-1].lower()
        replacement = match.group(0)
        for name, _, handler in _RULES:
            if match.group(name) is not None:
                replacement = handler(match, last_word)
                break
        pieces.append(replacement)
        replacement_words = _WORD_RE.findall(replacement)
        if replacement_words:
            last_word = replacement_words[-1].lower()
        position = match.end()
    pieces.append(text[position:])
    return " ".join("".join(pieces).split())
