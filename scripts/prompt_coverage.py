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

# Allowed letters are exactly those the tg frontend maps to phonemes (the
# Tajik alphabet plus the Russian loanword letters); digits and a fixed
# punctuation set are also allowed. Deriving them from the pack keeps this
# script in sync with the frontend instead of redeclaring the alphabet.
_ALLOWED_LETTERS = frozenset(LETTER_TO_IPA) | frozenset(letter.upper() for letter in LETTER_TO_IPA)
_PUNCTUATION = frozenset(".,!?;:—–-()«»\"'…%№$€/+")
_DIGITS = frozenset("0123456789")
_ID_RE = re.compile(r"^tg-(?P<category>[a-z_]+)-(?P<number>\d{4})$")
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


def _charset_errors(text: str) -> list[str]:
    """Return descriptions of characters outside the allowed Tajik set."""
    bad: list[str] = []
    for char in text:
        if char.isspace() or char in _DIGITS or char in _ALLOWED_LETTERS or char in _PUNCTUATION:
            continue
        bad.append(f"disallowed character {char!r} (U+{ord(char):04X})")
    return bad


def load_prompts(directory: Path) -> tuple[list[Prompt], list[str]]:
    """Read and validate every ``*.tsv`` file in a prompt directory.

    Args:
        directory: Directory holding the per-category TSV files.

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
            pid, text, category, source, license_ = (field.strip() for field in fields)
            row_errors = _validate_row(pid, text, category, source, license_, where)
            errors.extend(row_errors)
            if row_errors:
                continue
            if pid in seen_ids:
                errors.append(f"{where}: duplicate id {pid!r}")
                continue
            spoken = " ".join(frontend.process(text).words).lower()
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
    pid: str, text: str, category: str, source: str, license_: str, where: str
) -> list[str]:
    """Validate one row's fields, returning error descriptions."""
    errors: list[str] = []
    match = _ID_RE.match(pid)
    if match is None:
        errors.append(f"{where}: id {pid!r} must match tg-<category>-<NNNN>")
    elif match.group("category") != category:
        errors.append(f"{where}: id category != row category {category!r}")
    if category not in CATEGORIES:
        errors.append(f"{where}: unknown category {category!r}")
    if not text:
        errors.append(f"{where}: empty text")
    else:
        words = len(text.split())
        if not MIN_WORDS <= words <= MAX_WORDS:
            errors.append(f"{where}: {words} words, expected {MIN_WORDS}-{MAX_WORDS}")
        errors.extend(f"{where}: {message}" for message in _charset_errors(text))
    if not source:
        errors.append(f"{where}: empty source")
    if not license_:
        errors.append(f"{where}: empty license")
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
    for prompt in prompts:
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
    )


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
    lines: list[str] = ["# Tajik prompt-set coverage", ""]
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
    lines += ["", "Rarest observed diphones:", "", "| Diphone | Count |", "|---|---|"]
    for pair, count in report.rarest_diphones:
        lines.append(f"| {_pair_text(pair)} | {count} |")
    lines += ["", f"Missing diphones ({len(report.missing_diphones)}):", "", "```text"]
    lines.append(_wrap_pairs(report.missing_diphones))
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
    args = parser.parse_args(argv)
    prompts, errors = load_prompts(args.prompts)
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
