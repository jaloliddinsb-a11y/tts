"""Coverage report for the Tajik recording prompt set.

Reads the per-category TSV files under ``data/recording/tg/prompts``,
validates every row, runs the Tajik text frontend on each sentence, and
reports phoneme, diphone, and stressed-vowel coverage plus length and
sentence-type statistics. The phoneme inventory is taken from the ``tg``
language pack (``multivoice_text.languages.tg.phonemes.INVENTORY``), never
redeclared here. Output is Markdown by default or JSON with ``--format
json``; validation errors are written to stderr and exit with code 1.
``--select N`` greedily picks a subset of N prompts that maximizes diphone
coverage and writes the selected ids.

Rows are parsed without any stripping, exactly as the recorder reads them,
so a validated id is the same progress key and filename part at recording
time. Per-category word bounds (``long`` 20-30, ``short`` 3-4 written words)
are always enforced; ``--targets`` additionally enforces the kit's minimum
sentence counts per category.
"""

import argparse
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

from multivoice_text import Frontend
from multivoice_text.languages.tg.phonemes import INVENTORY, LETTER_TO_IPA, VOWEL_PHONEMES

CATEGORIES: tuple[str, ...] = (
    "general",
    "questions",
    "exclamations",
    "numbers",
    "dates_times",
    "money",
    "loanwords",
    "izofa",
    "long",
    "short",
)
HEADER: tuple[str, ...] = ("id", "text", "category", "source", "license")
MIN_WORDS = 3
MAX_WORDS = 30
RAREST_LIMIT = 20
REQUIRED_SOURCE = "multivoice-authors"
REQUIRED_LICENSE = "CC0-1.0"
# Written-word bounds that tighten the global 3-30 range for two categories.
CATEGORY_WORD_BOUNDS: dict[str, tuple[int, int]] = {"long": (20, 30), "short": (3, 4)}
# Minimum sentences per category and the allowed total, from the kit brief.
CATEGORY_MINIMUMS: dict[str, int] = {
    "general": 1600,
    "questions": 400,
    "exclamations": 200,
    "numbers": 300,
    "dates_times": 250,
    "money": 200,
    "loanwords": 250,
    "izofa": 250,
    "long": 150,
    "short": 150,
}
TOTAL_RANGE = (3000, 5000)
# Letters whose phonemes occur essentially only in Russian loanwords; the
# phonemes are read from the language pack, not redeclared.
_LOAN_LETTERS = "цщыж"
LOAN_PHONEMES: frozenset[str] = frozenset(LETTER_TO_IPA[letter] for letter in _LOAN_LETTERS)
IOTATED_PHONEMES: frozenset[str] = frozenset(
    phoneme for phoneme in VOWEL_PHONEMES if phoneme.startswith("j")
)

# Allowed letters are exactly those the tg frontend maps to phonemes (the
# Tajik alphabet plus the Russian loanword letters); digits and a fixed
# punctuation set are also allowed. Deriving them from the pack keeps this
# script in sync with the frontend instead of redeclaring the alphabet.
_ALLOWED_LETTERS = frozenset(LETTER_TO_IPA) | frozenset(letter.upper() for letter in LETTER_TO_IPA)
_PUNCTUATION = frozenset(".,!?;:—–-()«»\"'…%№$€/+")
_DIGITS = frozenset("0123456789")
_ID_RE = re.compile(r"^tg-(?P<category>[a-z_]+)-(?P<number>\d{4})$")
_LICENSE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.+-]*$")
_LENGTH_BINS: tuple[tuple[str, int, int], ...] = (
    ("1-4", 1, 4),
    ("5-8", 5, 8),
    ("9-12", 9, 12),
    ("13-16", 13, 16),
    ("17-20", 17, 20),
    ("21-25", 21, 25),
    ("26-30", 26, 30),
    ("31+", 31, 10**9),
)


@dataclass(frozen=True)
class Prompt:
    """One validated prompt row.

    Attributes:
        id: Stable prompt id, ``tg-<category>-<NNNN>``.
        text: Written Tajik sentence (may contain digits).
        category: Prompt category.
        source: Provenance label.
        license: SPDX license identifier.
    """

    id: str
    text: str
    category: str
    source: str
    license: str


@dataclass(frozen=True)
class CategoryStats:
    """Sentence and word counts for one category.

    Attributes:
        sentences: Number of prompts in the category.
        words: Total normalized (spoken-form) words in the category.
    """

    sentences: int
    words: int


@dataclass(frozen=True)
class MissingBreakdown:
    """Disjoint grouping of the missing diphones.

    A missing diphone is counted in exactly one of the four groups, so the
    groups always sum to the number of missing diphones.

    Attributes:
        loan_only: Missing diphones involving a loanword-letter phoneme but
            no iotated vowel.
        iotated_only: Missing diphones involving an iotated vowel but no
            loanword-letter phoneme.
        both: Missing diphones involving one phoneme of each class.
        remaining: Missing diphones involving neither class, sorted.
    """

    loan_only: int
    iotated_only: int
    both: int
    remaining: list[tuple[str, str]]


@dataclass(frozen=True)
class CoverageReport:
    """Aggregated coverage statistics for a prompt set.

    Attributes:
        total_sentences: Number of prompts analyzed.
        total_words: Total normalized words across all prompts.
        per_category: Per-category sentence and word counts.
        phoneme_counts: Occurrences of each inventory phoneme.
        missing_phonemes: Inventory phonemes never observed, sorted.
        diphone_counts: Occurrences of each observed diphone (within words
            and across word boundaries).
        possible_diphones: Size of the full inventory cross product.
        missing_diphones: Inventory diphones never observed, sorted.
        rarest_diphones: Observed diphones with the lowest counts.
        stressed_vowel_counts: Occurrences of each stressed vowel phoneme.
        missing_stressed_vowels: Vowel phonemes never stressed, sorted.
        length_histogram: Normalized sentence-length bucket counts.
        questions: Prompts whose written text ends with ``?``.
        exclamations: Prompts whose written text ends with ``!``.
        missing_breakdown: Disjoint grouping of the missing diphones.
        in_bounds: Per bounded category, the number of prompts whose written
            word count lies inside ``CATEGORY_WORD_BOUNDS``.
    """

    total_sentences: int
    total_words: int
    per_category: dict[str, CategoryStats]
    phoneme_counts: Counter[str]
    missing_phonemes: list[str]
    diphone_counts: Counter[tuple[str, str]]
    possible_diphones: int
    missing_diphones: list[tuple[str, str]]
    rarest_diphones: list[tuple[tuple[str, str], int]]
    stressed_vowel_counts: Counter[str]
    missing_stressed_vowels: list[str]
    length_histogram: dict[str, int]
    questions: int
    exclamations: int
    missing_breakdown: MissingBreakdown
    in_bounds: dict[str, int]


def written_words(text: str) -> list[str]:
    """Return the lexical tokens of a written sentence.

    Whitespace-separated tokens made only of punctuation or symbols (a
    stray ``—``, ``...`` or ``!``) are not words and are dropped.

    Args:
        text: Written sentence.

    Returns:
        The tokens containing at least one letter or digit.
    """
    return [token for token in text.split() if any(char.isalnum() for char in token)]


def _charset_errors(text: str) -> list[str]:
    """Return descriptions of characters outside the allowed Tajik set."""
    bad: list[str] = []
    for char in text:
        if char == " " or char in _DIGITS or char in _ALLOWED_LETTERS or char in _PUNCTUATION:
            continue
        bad.append(f"disallowed character {char!r} (U+{ord(char):04X})")
    return bad


def load_prompts(
    directory: Path,
    *,
    expected_source: str | None = REQUIRED_SOURCE,
    expected_license: str | None = REQUIRED_LICENSE,
) -> tuple[list[Prompt], list[str]]:
    """Read and validate every ``*.tsv`` file in a prompt directory.

    Fields are taken exactly as written between tabs, with no stripping, so
    the ids and texts validated here are the ones the recorder reads.

    Args:
        directory: Directory holding the per-category TSV files.
        expected_source: Required ``source`` value for every row, or
            ``None`` to accept any non-empty source.
        expected_license: Required ``license`` value for every row, or
            ``None`` to accept any SPDX-style identifier.

    Returns:
        A tuple of the validated prompts (in file then line order) and a
        list of human-readable validation errors. A non-empty error list
        means the set must not be used for recording.
    """
    prompts: list[Prompt] = []
    errors: list[str] = []
    if not directory.is_dir():
        return prompts, [f"prompt directory not found: {directory}"]
    frontend = Frontend("tg")
    seen_ids: set[str] = set()
    seen_spoken: dict[str, str] = {}
    files = sorted(directory.glob("*.tsv"))
    if not files:
        return prompts, [f"no TSV files found in {directory}"]
    for path in files:
        lines = path.read_text(encoding="utf-8").splitlines()
        if not lines or lines[0].split("\t") != list(HEADER):
            errors.append(f"{path.name}: line 1: header must be {'/'.join(HEADER)}")
            continue
        for number, line in enumerate(lines[1:], start=2):
            if not line.strip():
                continue
            fields = line.split("\t")
            where = f"{path.name}: line {number}"
            if len(fields) != len(HEADER):
                errors.append(f"{where}: expected {len(HEADER)} columns, got {len(fields)}")
                continue
            pid, text, category, source, license_ = fields
            row_errors = _validate_row(
                pid, text, category, source, license_, where, expected_source, expected_license
            )
            errors.extend(row_errors)
            if row_errors:
                continue
            if pid in seen_ids:
                errors.append(f"{where}: duplicate id {pid!r}")
                continue
            spoken = " ".join(frontend.process(text).words).lower()
            if not spoken:
                errors.append(f"{where}: text has no spoken words after normalization")
                continue
            if spoken in seen_spoken:
                errors.append(f"{where}: duplicate of {seen_spoken[spoken]!r} after normalization")
                continue
            seen_ids.add(pid)
            seen_spoken[spoken] = pid
            prompts.append(
                Prompt(id=pid, text=text, category=category, source=source, license=license_)
            )
    return prompts, errors


def _validate_row(
    pid: str,
    text: str,
    category: str,
    source: str,
    license_: str,
    where: str,
    expected_source: str | None,
    expected_license: str | None,
) -> list[str]:
    """Validate one row's fields, returning error descriptions."""
    errors: list[str] = []
    for name, value in (
        ("id", pid),
        ("text", text),
        ("category", category),
        ("source", source),
        ("license", license_),
    ):
        if value != value.strip():
            errors.append(f"{where}: {name} has leading or trailing whitespace")
    match = _ID_RE.match(pid)
    if match is None:
        errors.append(f"{where}: id {pid!r} must match tg-<category>-<NNNN>")
    elif match.group("category") != category:
        errors.append(f"{where}: id category != row category {category!r}")
    if category not in CATEGORIES:
        errors.append(f"{where}: unknown category {category!r}")
    if not text.strip():
        errors.append(f"{where}: empty text")
    else:
        words = len(written_words(text))
        low, high = CATEGORY_WORD_BOUNDS.get(category, (MIN_WORDS, MAX_WORDS))
        if not low <= words <= high:
            errors.append(f"{where}: {words} words, expected {low}-{high} for {category!r}")
        errors.extend(f"{where}: {message}" for message in _charset_errors(text))
    errors.extend(_provenance_errors(source, license_, where, expected_source, expected_license))
    return errors


def _provenance_errors(
    source: str,
    license_: str,
    where: str,
    expected_source: str | None,
    expected_license: str | None,
) -> list[str]:
    """Validate the source and license fields."""
    errors: list[str] = []
    if not source.strip():
        errors.append(f"{where}: empty source")
    elif expected_source is not None and source != expected_source:
        errors.append(f"{where}: source {source!r} must be {expected_source!r}")
    if not license_.strip():
        errors.append(f"{where}: empty license")
    elif expected_license is not None and license_ != expected_license:
        errors.append(f"{where}: license {license_!r} must be {expected_license!r}")
    elif expected_license is None and not _LICENSE_RE.match(license_):
        errors.append(f"{where}: license {license_!r} is not an SPDX-style identifier")
    return errors


def target_errors(prompts: list[Prompt]) -> list[str]:
    """Check the kit's category minimums and total size.

    Per-row word bounds are validated in ``load_prompts``; this checks the
    set as a whole.

    Args:
        prompts: Validated prompts.

    Returns:
        Human-readable shortfalls; empty when every target is met.
    """
    errors: list[str] = []
    counts = Counter(prompt.category for prompt in prompts)
    for category, minimum in CATEGORY_MINIMUMS.items():
        if counts[category] < minimum:
            errors.append(f"category {category!r}: {counts[category]} sentences, need {minimum}+")
    low, high = TOTAL_RANGE
    if not low <= len(prompts) <= high:
        errors.append(f"total {len(prompts)} sentences, expected {low}-{high}")
    if not any("$" in prompt.text for prompt in prompts if prompt.category == "money"):
        errors.append("category 'money': no example with the $ symbol")
    return errors


def _diphones(phonemes: list[list[str]]) -> list[tuple[str, str]]:
    """Return diphones within words and across adjacent word boundaries."""
    pairs: list[tuple[str, str]] = []
    previous_last: str | None = None
    for word in phonemes:
        if not word:
            previous_last = None
            continue
        pairs.extend(pairwise(word))
        if previous_last is not None:
            pairs.append((previous_last, word[0]))
        previous_last = word[-1]
    return pairs


def analyze(prompts: list[Prompt]) -> CoverageReport:
    """Run the frontend on every prompt and aggregate coverage statistics.

    Args:
        prompts: Validated prompts (see ``load_prompts``).

    Returns:
        The aggregated coverage report.
    """
    frontend = Frontend("tg")
    phoneme_counts: Counter[str] = Counter()
    diphone_counts: Counter[tuple[str, str]] = Counter()
    stressed_vowel_counts: Counter[str] = Counter()
    per_category: dict[str, CategoryStats] = {
        category: CategoryStats(sentences=0, words=0) for category in CATEGORIES
    }
    histogram: dict[str, int] = {label: 0 for label, _, _ in _LENGTH_BINS}
    total_words = 0
    questions = 0
    exclamations = 0
    in_bounds: dict[str, int] = dict.fromkeys(CATEGORY_WORD_BOUNDS, 0)
    for prompt in prompts:
        bounds = CATEGORY_WORD_BOUNDS.get(prompt.category)
        if bounds is not None and bounds[0] <= len(written_words(prompt.text)) <= bounds[1]:
            in_bounds[prompt.category] += 1
        result = frontend.process(prompt.text)
        words = result.words
        phonemes = result.phonemes
        total_words += len(words)
        stats = per_category[prompt.category]
        per_category[prompt.category] = CategoryStats(stats.sentences + 1, stats.words + len(words))
        for word_phonemes in phonemes:
            phoneme_counts.update(word_phonemes)
        diphone_counts.update(_diphones(phonemes))
        for word_phonemes, stress in zip(phonemes, result.stress, strict=True):
            if 0 <= stress < len(word_phonemes) and word_phonemes[stress] in VOWEL_PHONEMES:
                stressed_vowel_counts[word_phonemes[stress]] += 1
        for label, low, high in _LENGTH_BINS:
            if low <= len(words) <= high:
                histogram[label] += 1
                break
        stripped = prompt.text.rstrip()
        if stripped.endswith("?"):
            questions += 1
        elif stripped.endswith("!"):
            exclamations += 1
    inventory = sorted(INVENTORY)
    missing_phonemes = [phoneme for phoneme in inventory if phoneme not in phoneme_counts]
    all_diphones = [(first, second) for first in inventory for second in inventory]
    missing_diphones = [pair for pair in all_diphones if pair not in diphone_counts]
    rarest = sorted(diphone_counts.items(), key=lambda item: (item[1], item[0]))[:RAREST_LIMIT]
    vowels = sorted(VOWEL_PHONEMES)
    missing_stressed = [vowel for vowel in vowels if vowel not in stressed_vowel_counts]
    return CoverageReport(
        total_sentences=len(prompts),
        total_words=total_words,
        per_category=per_category,
        phoneme_counts=phoneme_counts,
        missing_phonemes=missing_phonemes,
        diphone_counts=diphone_counts,
        possible_diphones=len(all_diphones),
        missing_diphones=missing_diphones,
        rarest_diphones=rarest,
        stressed_vowel_counts=stressed_vowel_counts,
        missing_stressed_vowels=missing_stressed,
        length_histogram=histogram,
        questions=questions,
        exclamations=exclamations,
        missing_breakdown=_breakdown(missing_diphones),
        in_bounds=in_bounds,
    )


def _breakdown(missing: list[tuple[str, str]]) -> MissingBreakdown:
    """Split missing diphones into disjoint groups (see ``MissingBreakdown``)."""
    loan_only = iotated_only = both = 0
    remaining: list[tuple[str, str]] = []
    for pair in missing:
        has_loan = any(phoneme in LOAN_PHONEMES for phoneme in pair)
        has_iotated = any(phoneme in IOTATED_PHONEMES for phoneme in pair)
        if has_loan and has_iotated:
            both += 1
        elif has_loan:
            loan_only += 1
        elif has_iotated:
            iotated_only += 1
        else:
            remaining.append(pair)
    return MissingBreakdown(loan_only, iotated_only, both, remaining)


def greedy_select(prompts: list[Prompt], count: int) -> list[str]:
    """Greedily select prompts that maximize distinct diphone coverage.

    Each step picks the prompt adding the most unseen diphones (within
    words and across the prompt's own word boundaries); ties break by
    prompt id for determinism.

    Args:
        prompts: Validated prompts to choose from.
        count: Maximum number of prompts to select.

    Returns:
        Selected prompt ids in selection order.
    """
    frontend = Frontend("tg")
    candidates: dict[str, set[tuple[str, str]]] = {
        prompt.id: set(_diphones(frontend.process(prompt.text).phonemes)) for prompt in prompts
    }
    covered: set[tuple[str, str]] = set()
    selected: list[str] = []
    remaining = dict(candidates)
    for _ in range(min(count, len(prompts))):
        best_id = ""
        best_gain = -1
        for pid in sorted(remaining):
            gain = len(remaining[pid] - covered)
            if gain > best_gain:
                best_gain = gain
                best_id = pid
        if best_gain <= 0:
            break
        selected.append(best_id)
        covered |= remaining.pop(best_id)
    return selected


def _pair_text(pair: tuple[str, str]) -> str:
    """Render a diphone as ``a b`` for tables and JSON keys."""
    return f"{pair[0]} {pair[1]}"


def render_markdown(report: CoverageReport, selected: list[str] | None = None) -> str:
    """Render a coverage report as a Markdown document.

    Args:
        report: Aggregated coverage report.
        selected: Optional greedy-selection ids to summarize.

    Returns:
        The Markdown report text.
    """
    lines: list[str] = [
        "<!--",
        "Generated by `uv run python scripts/prompt_coverage.py --prompts",
        "data/recording/tg/prompts > data/recording/tg/COVERAGE.md`.",
        "Do not edit by hand: every number below is computed from the TSV files.",
        "-->",
        "",
        "# Tajik prompt-set coverage",
        "",
        "> **Status:** draft. The prompt set requires native-speaker review before recording.",
        "",
    ]
    lines.append(f"- Sentences: {report.total_sentences}")
    lines.append(f"- Normalized words: {report.total_words}")
    total = report.total_sentences
    share_q = 100.0 * report.questions / total if total else 0.0
    share_e = 100.0 * report.exclamations / total if total else 0.0
    lines.append(f"- Questions: {report.questions} ({share_q:.1f}%)")
    lines.append(f"- Exclamations: {report.exclamations} ({share_e:.1f}%)")
    lines += ["", "## Per-category counts", "", "| Category | Sentences | Words |", "|---|---|---|"]
    for category in CATEGORIES:
        stats = report.per_category[category]
        lines.append(f"| {category} | {stats.sentences} | {stats.words} |")
    lines += ["", "## Category targets", "", _targets_intro(), ""]
    lines += [
        "| Category | Sentences | Minimum | Written-word bounds | Rows in bounds |",
        "|---|---|---|---|---|",
    ]
    for category in CATEGORIES:
        bounds = CATEGORY_WORD_BOUNDS.get(category)
        bound_text = f"{bounds[0]}-{bounds[1]}" if bounds else f"{MIN_WORDS}-{MAX_WORDS}"
        inside = report.in_bounds.get(category)
        inside_text = f"{inside}/{report.per_category[category].sentences}" if bounds else "n/a"
        minimum = CATEGORY_MINIMUMS[category]
        lines.append(
            f"| {category} | {report.per_category[category].sentences} | {minimum}+ "
            f"| {bound_text} | {inside_text} |"
        )
    lines += ["", "## Phoneme inventory coverage", ""]
    covered_phonemes = len(INVENTORY) - len(report.missing_phonemes)
    lines.append(f"Covered {covered_phonemes}/{len(INVENTORY)} inventory phonemes.")
    lines += ["", "| Phoneme | Count |", "|---|---|"]
    for phoneme in sorted(INVENTORY):
        lines.append(f"| {phoneme} | {report.phoneme_counts.get(phoneme, 0)} |")
    lines += ["", f"Never seen: {', '.join(report.missing_phonemes) or 'none'}", ""]
    lines += ["## Diphone coverage", ""]
    covered_diphones = len(report.diphone_counts)
    lines.append(
        f"Covered {covered_diphones}/{report.possible_diphones} possible diphones "
        f"({100.0 * covered_diphones / report.possible_diphones:.1f}%)."
    )
    lines += _breakdown_lines(report)
    lines += ["", "Rarest observed diphones:", "", "| Diphone | Count |", "|---|---|"]
    for pair, count in report.rarest_diphones:
        lines.append(f"| {_pair_text(pair)} | {count} |")
    lines += ["", "Remaining missing diphones:", "", "```text"]
    lines.append(_wrap_pairs(report.missing_breakdown.remaining))
    lines += ["```", ""]
    lines += ["## Stressed-vowel coverage", "", "| Vowel | Times stressed |", "|---|---|"]
    for vowel in sorted(VOWEL_PHONEMES):
        lines.append(f"| {vowel} | {report.stressed_vowel_counts.get(vowel, 0)} |")
    lines += ["", f"Never stressed: {', '.join(report.missing_stressed_vowels) or 'none'}", ""]
    lines += [
        "## Sentence-length histogram (normalized words)",
        "",
        "| Words | Sentences |",
        "|---|---|",
    ]
    for label, _, _ in _LENGTH_BINS:
        lines.append(f"| {label} | {report.length_histogram[label]} |")
    if selected is not None:
        lines += ["", "## Greedy selection", "", f"Selected {len(selected)} prompts.", ""]
        lines.append("```text")
        lines.append("\n".join(selected))
        lines.append("```")
    lines.append("")
    return "\n".join(lines)


def _targets_intro() -> str:
    """Describe the category targets table."""
    low, high = TOTAL_RANGE
    return (
        f"Minimum sentence counts follow the kit brief; the total must lie in {low}-{high}. "
        "Word bounds count written lexical tokens (standalone punctuation does not count) "
        "and are enforced per row."
    )


def _breakdown_lines(report: CoverageReport) -> list[str]:
    """Render the disjoint missing-diphone breakdown."""
    groups = report.missing_breakdown
    missing = len(report.missing_diphones)
    loan = ", ".join(f"`{phoneme}`" for phoneme in sorted(LOAN_PHONEMES))
    iotated = ", ".join(f"`{phoneme}`" for phoneme in sorted(IOTATED_PHONEMES))
    return [
        "",
        f"### Missing diphones ({missing})",
        "",
        "Each missing diphone is counted in exactly one row, so the rows sum to the total.",
        "",
        "| Group | Missing diphones |",
        "|---|---|",
        f"| Involve a loanword-letter phoneme ({loan}) only | {groups.loan_only} |",
        f"| Involve an iotated vowel ({iotated}) only | {groups.iotated_only} |",
        f"| Involve one phoneme of each class | {groups.both} |",
        f"| Involve neither class | {len(groups.remaining)} |",
        f"| **Total** | **{missing}** |",
        "",
        "This report only counts pairs; it does not decide which missing combinations occur in",
        "natural Tajik. Judge the remaining list during native-speaker review and add targeted",
        "sentences only where the combination is natural.",
    ]


def _wrap_pairs(pairs: list[tuple[str, str]], width: int = 96) -> str:
    """Wrap diphone pairs into space-separated lines of at most width chars."""
    tokens = [_pair_text(pair) for pair in pairs]
    out: list[str] = []
    current = ""
    for token in tokens:
        if current and len(current) + 1 + len(token) > width:
            out.append(current)
            current = token
        else:
            current = f"{current} {token}".strip()
    if current:
        out.append(current)
    return "\n".join(out)


def render_json(report: CoverageReport, selected: list[str] | None = None) -> str:
    """Render a coverage report as a JSON document.

    Args:
        report: Aggregated coverage report.
        selected: Optional greedy-selection ids to include.

    Returns:
        The JSON report text.
    """
    payload: dict[str, object] = {
        "total_sentences": report.total_sentences,
        "total_words": report.total_words,
        "questions": report.questions,
        "exclamations": report.exclamations,
        "per_category": {
            category: {"sentences": stats.sentences, "words": stats.words}
            for category, stats in report.per_category.items()
        },
        "phoneme_counts": dict(report.phoneme_counts),
        "missing_phonemes": report.missing_phonemes,
        "diphone_counts": {
            _pair_text(pair): count for pair, count in report.diphone_counts.items()
        },
        "possible_diphones": report.possible_diphones,
        "covered_diphones": len(report.diphone_counts),
        "missing_diphones": [_pair_text(pair) for pair in report.missing_diphones],
        "rarest_diphones": [
            {"diphone": _pair_text(pair), "count": count} for pair, count in report.rarest_diphones
        ],
        "stressed_vowel_counts": dict(report.stressed_vowel_counts),
        "missing_stressed_vowels": report.missing_stressed_vowels,
        "length_histogram": report.length_histogram,
        "missing_breakdown": {
            "loan_only": report.missing_breakdown.loan_only,
            "iotated_only": report.missing_breakdown.iotated_only,
            "both": report.missing_breakdown.both,
            "remaining": [_pair_text(pair) for pair in report.missing_breakdown.remaining],
        },
        "in_bounds": report.in_bounds,
    }
    if selected is not None:
        payload["selected"] = selected
    return json.dumps(payload, ensure_ascii=False, indent=2)


def main(argv: list[str] | None = None) -> int:
    """Run the coverage report CLI.

    Args:
        argv: Command-line arguments; defaults to ``sys.argv[1:]``.

    Returns:
        Process exit code: 0 on success, 1 on validation or input errors.
    """
    parser = argparse.ArgumentParser(description="Tajik recording prompt-set coverage report")
    parser.add_argument(
        "--prompts", type=Path, default=Path("data/recording/tg/prompts"), help="TSV directory"
    )
    parser.add_argument("--format", choices=("markdown", "json"), default="markdown")
    parser.add_argument("--select", type=int, default=None, metavar="N", help="greedy subset size")
    parser.add_argument(
        "--select-out", type=Path, default=None, help="write selected ids here instead of stdout"
    )
    parser.add_argument(
        "--targets",
        action="store_true",
        help="also enforce the kit's category minimums and total size (use on the full set)",
    )
    parser.add_argument(
        "--generic-provenance",
        action="store_true",
        help="accept any non-empty source and SPDX-style license, not the repository's own",
    )
    args = parser.parse_args(argv)
    prompts, errors = load_prompts(
        args.prompts,
        expected_source=None if args.generic_provenance else REQUIRED_SOURCE,
        expected_license=None if args.generic_provenance else REQUIRED_LICENSE,
    )
    if not errors and args.targets:
        errors = target_errors(prompts)
    if errors:
        for error in errors:
            sys.stderr.write(f"validation error: {error}\n")
        return 1
    if not prompts:
        sys.stderr.write("no prompts to analyze\n")
        return 1
    report = analyze(prompts)
    selected: list[str] | None = None
    if args.select is not None:
        if args.select < 1:
            sys.stderr.write("--select must be a positive integer\n")
            return 1
        selected = greedy_select(prompts, args.select)
        if args.select_out is not None:
            args.select_out.write_text("\n".join(selected) + "\n", encoding="utf-8")
        else:
            sys.stdout.write("\n".join(selected) + "\n")
            return 0
    if args.format == "json":
        sys.stdout.write(render_json(report, selected) + "\n")
    else:
        sys.stdout.write(render_markdown(report, selected))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
