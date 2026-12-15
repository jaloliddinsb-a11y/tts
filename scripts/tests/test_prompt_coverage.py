import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from multivoice_text.languages.tg.phonemes import INVENTORY
from scripts.prompt_coverage import (
    CATEGORY_WORD_BOUNDS,
    HEADER,
    IOTATED_PHONEMES,
    LOAN_PHONEMES,
    Prompt,
    analyze,
    greedy_select,
    load_prompts,
    main,
    render_json,
    render_markdown,
    target_errors,
    written_words,
)

HEADER_LINE = "\t".join(HEADER)
GENERAL = ["Ман имрӯз ба бозор меравам.", "Мо ҳар рӯз кор мекунем."]
QUESTIONS = ["Оё ту чой менӯшӣ?"]
EXCLAMATIONS = ["Салом, ҷаҳони зебо!"]


def _write_prompts(directory: Path, category: str, texts: list[str]) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{category}.tsv"
    lines = [HEADER_LINE]
    for index, text in enumerate(texts, start=1):
        pid = f"tg-{category}-{index:04d}"
        lines.append(f"{pid}\t{text}\t{category}\tmultivoice-authors\tCC0-1.0")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _fixture_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "prompts"
    _write_prompts(directory, "general", GENERAL)
    _write_prompts(directory, "questions", QUESTIONS)
    _write_prompts(directory, "exclamations", EXCLAMATIONS)
    return directory


def test_load_valid(tmp_path: Path) -> None:
    prompts, errors = load_prompts(_fixture_dir(tmp_path))
    assert errors == []
    assert len(prompts) == 4
    # Files are read in sorted name order, then line order.
    assert [prompt.category for prompt in prompts] == [
        "exclamations",
        "general",
        "general",
        "questions",
    ]
    first_general = prompts[1]
    assert first_general.id == "tg-general-0001"
    assert first_general.license == "CC0-1.0"


def test_missing_directory(tmp_path: Path) -> None:
    prompts, errors = load_prompts(tmp_path / "nope")
    assert prompts == []
    assert errors


def test_bad_header(tmp_path: Path) -> None:
    directory = tmp_path / "prompts"
    directory.mkdir()
    (directory / "general.tsv").write_text("wrong\theader\n", encoding="utf-8")
    _, errors = load_prompts(directory)
    assert any("header" in error for error in errors)


def test_duplicate_id(tmp_path: Path) -> None:
    directory = tmp_path / "prompts"
    directory.mkdir()
    row = "tg-general-0001\tМан имрӯз ба бозор меравам.\tgeneral\tmultivoice-authors\tCC0-1.0"
    (directory / "general.tsv").write_text(f"{HEADER_LINE}\n{row}\n{row}\n", encoding="utf-8")
    _, errors = load_prompts(directory)
    assert any("duplicate id" in error for error in errors)


def test_unknown_category(tmp_path: Path) -> None:
    directory = tmp_path / "prompts"
    directory.mkdir()
    row = "tg-foo-0001\tМан имрӯз ба бозор меравам.\tfoo\tmultivoice-authors\tCC0-1.0"
    (directory / "foo.tsv").write_text(f"{HEADER_LINE}\n{row}\n", encoding="utf-8")
    _, errors = load_prompts(directory)
    assert any("unknown category" in error for error in errors)


def test_word_count_bounds(tmp_path: Path) -> None:
    directory = tmp_path / "prompts"
    _write_prompts(directory, "short", ["Салом ҷаҳон."])
    _, errors = load_prompts(directory)
    assert any("words" in error for error in errors)


def test_latin_character_rejected(tmp_path: Path) -> None:
    directory = tmp_path / "prompts"
    _write_prompts(directory, "general", ["Ман salom имрӯз ба бозор меравам."])
    _, errors = load_prompts(directory)
    assert any("disallowed character" in error for error in errors)


def test_normalized_duplicate(tmp_path: Path) -> None:
    directory = tmp_path / "prompts"
    _write_prompts(directory, "money", ["Ман 25 сомонӣ дорам.", "Ман бисту панҷ сомонӣ дорам."])
    _, errors = load_prompts(directory)
    assert any("after normalization" in error for error in errors)


def test_analyze_counts(tmp_path: Path) -> None:
    prompts, errors = load_prompts(_fixture_dir(tmp_path))
    assert errors == []
    report = analyze(prompts)
    assert report.total_sentences == 4
    assert report.per_category["general"].sentences == 2
    assert report.questions == 1
    assert report.exclamations == 1
    assert report.phoneme_counts["dʒ"] > 0
    assert "ɕː" in report.missing_phonemes
    assert report.possible_diphones == len(INVENTORY) ** 2
    assert sum(report.diphone_counts.values()) > 0
    assert sum(report.length_histogram.values()) == 4


def test_analyze_stressed_vowels(tmp_path: Path) -> None:
    prompts, _ = load_prompts(_fixture_dir(tmp_path))
    report = analyze(prompts)
    assert sum(report.stressed_vowel_counts.values()) > 0
    assert report.missing_stressed_vowels


def test_greedy_select(tmp_path: Path) -> None:
    prompts, _ = load_prompts(_fixture_dir(tmp_path))
    selected = greedy_select(prompts, 2)
    assert len(selected) == 2
    assert len(set(selected)) == 2
    assert set(selected) <= {prompt.id for prompt in prompts}
    assert greedy_select(prompts, 2) == selected


def test_greedy_select_prefix_consistent(tmp_path: Path) -> None:
    prompts, _ = load_prompts(_fixture_dir(tmp_path))
    small = greedy_select(prompts, 1)
    large = greedy_select(prompts, 3)
    assert len(small) == 1
    assert len(large) == 3
    assert large[0] == small[0]


def test_render_markdown(tmp_path: Path) -> None:
    prompts, _ = load_prompts(_fixture_dir(tmp_path))
    text = render_markdown(analyze(prompts), selected=["tg-general-0001"])
    assert "# Tajik prompt-set coverage" in text
    assert "## Diphone coverage" in text
    assert "## Greedy selection" in text
    assert "tg-general-0001" in text


def test_render_json(tmp_path: Path) -> None:
    prompts, _ = load_prompts(_fixture_dir(tmp_path))
    payload = json.loads(render_json(analyze(prompts), selected=["tg-general-0001"]))
    assert payload["total_sentences"] == 4
    assert payload["possible_diphones"] == len(INVENTORY) ** 2
    assert payload["selected"] == ["tg-general-0001"]


def test_main_markdown(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    directory = _fixture_dir(tmp_path)
    assert main(["--prompts", str(directory)]) == 0
    assert "# Tajik prompt-set coverage" in capsys.readouterr().out


def test_main_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    directory = _fixture_dir(tmp_path)
    assert main(["--prompts", str(directory), "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["total_sentences"] == 4


def test_main_validation_error(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    directory = tmp_path / "prompts"
    _write_prompts(directory, "short", ["Салом ҷаҳон."])
    assert main(["--prompts", str(directory)]) == 1
    assert "validation error" in capsys.readouterr().err


def test_main_select_to_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    directory = _fixture_dir(tmp_path)
    out = tmp_path / "selected.txt"
    assert main(["--prompts", str(directory), "--select", "2", "--select-out", str(out)]) == 0
    assert len(out.read_text(encoding="utf-8").splitlines()) == 2
    assert "# Tajik prompt-set coverage" in capsys.readouterr().out


def test_main_select_stdout(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    directory = _fixture_dir(tmp_path)
    assert main(["--prompts", str(directory), "--select", "2"]) == 0
    out = capsys.readouterr().out
    assert len(out.splitlines()) == 2
    assert out.startswith("tg-")


def test_prompt_dataclass() -> None:
    prompt = Prompt(
        id="tg-general-0001", text="Салом.", category="general", source="x", license="CC0-1.0"
    )
    assert prompt.id == "tg-general-0001"


REPO_ROOT = Path(__file__).resolve().parents[2]
PROMPTS_DIR = REPO_ROOT / "data" / "recording" / "tg" / "prompts"


def _row(pid: str, text: str, category: str, source: str = "multivoice-authors") -> str:
    return f"{pid}\t{text}\t{category}\t{source}\tCC0-1.0"


def _write_rows(directory: Path, name: str, rows: list[str]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{name}.tsv").write_text("\n".join([HEADER_LINE, *rows]) + "\n", encoding="utf-8")


def test_written_words_ignores_standalone_punctuation() -> None:
    assert written_words("Салом — ҷаҳон ... !") == ["Салом", "ҷаҳон"]
    assert written_words("... — !") == []
    assert written_words("Ман 25 сомонӣ дорам.") == ["Ман", "25", "сомонӣ", "дорам."]


def test_punctuation_only_words_do_not_pass_length(tmp_path: Path) -> None:
    directory = tmp_path / "prompts"
    _write_rows(directory, "general", [_row("tg-general-0001", "Салом ... — !", "general")])
    _, errors = load_prompts(directory)
    assert any("words, expected" in error for error in errors)


def test_empty_spoken_form_rejected(tmp_path: Path) -> None:
    directory = tmp_path / "prompts"
    _write_rows(directory, "general", [_row("tg-general-0001", "- - -", "general")])
    prompts, errors = load_prompts(directory)
    assert prompts == []
    assert errors


def test_fields_are_not_stripped(tmp_path: Path) -> None:
    directory = tmp_path / "prompts"
    rows = [
        _row("tg-general-0001 ", "Ман имрӯз ба бозор меравам.", "general"),
        _row("tg-general-0002", " Мо ҳар рӯз кор мекунем.", "general"),
    ]
    _write_rows(directory, "general", rows)
    prompts, errors = load_prompts(directory)
    assert prompts == []
    assert sum("leading or trailing whitespace" in error for error in errors) == 2


def test_non_breaking_space_rejected(tmp_path: Path) -> None:
    directory = tmp_path / "prompts"
    _write_rows(
        directory, "general", [_row("tg-general-0001", "Ман имрӯз ба бозор меравам.", "general")]
    )
    _, errors = load_prompts(directory)
    assert any("U+00A0" in error for error in errors)


def test_repository_provenance_enforced(tmp_path: Path) -> None:
    directory = tmp_path / "prompts"
    _write_rows(
        directory,
        "general",
        [_row("tg-general-0001", "Ман имрӯз ба бозор меравам.", "general", source="someone")],
    )
    _, errors = load_prompts(directory)
    assert any("source" in error and "multivoice-authors" in error for error in errors)
    prompts, generic_errors = load_prompts(directory, expected_source=None, expected_license=None)
    assert generic_errors == []
    assert len(prompts) == 1


def test_generic_license_must_look_like_spdx(tmp_path: Path) -> None:
    directory = tmp_path / "prompts"
    row = "tg-general-0001\tМан имрӯз ба бозор меравам.\tgeneral\tx\tall rights reserved"
    directory.mkdir()
    (directory / "general.tsv").write_text(f"{HEADER_LINE}\n{row}\n", encoding="utf-8")
    _, errors = load_prompts(directory, expected_source=None, expected_license=None)
    assert any("SPDX" in error for error in errors)


def test_category_word_bounds(tmp_path: Path) -> None:
    directory = tmp_path / "prompts"
    five = "Ман ҳар рӯз ба бозор меравам."
    _write_rows(directory, "short", [_row("tg-short-0001", five, "short")])
    _write_rows(directory, "long", [_row("tg-long-0001", five, "long")])
    _, errors = load_prompts(directory)
    assert any("short.tsv" in error and "3-4" in error for error in errors)
    assert any("long.tsv" in error and "20-30" in error for error in errors)


def test_missing_breakdown_is_disjoint(tmp_path: Path) -> None:
    prompts, _ = load_prompts(_fixture_dir(tmp_path))
    report = analyze(prompts)
    groups = report.missing_breakdown
    total = groups.loan_only + groups.iotated_only + groups.both + len(groups.remaining)
    assert total == len(report.missing_diphones)
    assert all(not (set(pair) & (LOAN_PHONEMES | IOTATED_PHONEMES)) for pair in groups.remaining)
    assert {"ts", "ɕː", "ɨ", "ʒ"} == LOAN_PHONEMES
    assert {"ja", "je", "ju", "jɔ"} == IOTATED_PHONEMES


def test_target_errors_on_small_set(tmp_path: Path) -> None:
    prompts, _ = load_prompts(_fixture_dir(tmp_path))
    errors = target_errors(prompts)
    assert any("'general'" in error for error in errors)
    assert any("total" in error for error in errors)
    assert any("$" in error for error in errors)


def test_main_targets_flag(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    directory = _fixture_dir(tmp_path)
    assert main(["--prompts", str(directory), "--targets"]) == 1
    assert "validation error" in capsys.readouterr().err


def test_main_generic_provenance(tmp_path: Path) -> None:
    directory = tmp_path / "prompts"
    _write_rows(
        directory,
        "general",
        [_row("tg-general-0001", "Ман имрӯз ба бозор меравам.", "general", source="someone")],
    )
    assert main(["--prompts", str(directory)]) == 1
    assert main(["--prompts", str(directory), "--generic-provenance"]) == 0


def test_markdown_breakdown_sums_to_total(tmp_path: Path) -> None:
    prompts, _ = load_prompts(_fixture_dir(tmp_path))
    report = analyze(prompts)
    text = render_markdown(report)
    assert "### Missing diphones" in text
    assert f"| **Total** | **{len(report.missing_diphones)}** |" in text
    assert text.startswith("<!--")


@pytest.fixture(scope="module")
def real_prompts() -> list[Prompt]:
    prompts, errors = load_prompts(PROMPTS_DIR)
    assert errors == []
    return prompts


def test_corpus_targets(real_prompts: list[Prompt]) -> None:
    assert target_errors(real_prompts) == []


def test_corpus_category_bounds(real_prompts: list[Prompt]) -> None:
    for prompt in real_prompts:
        bounds = CATEGORY_WORD_BOUNDS.get(prompt.category)
        if bounds is not None:
            count = len(written_words(prompt.text))
            assert bounds[0] <= count <= bounds[1], prompt.id


def test_corpus_money_has_dollar_examples(real_prompts: list[Prompt]) -> None:
    assert sum("$" in p.text for p in real_prompts if p.category == "money") >= 10


def test_corpus_phone_numbers_are_unassignable(real_prompts: list[Prompt]) -> None:
    phone = re.compile(r"\+\d[\d ]*\d")
    found = 0
    for prompt in real_prompts:
        for number in phone.findall(prompt.text):
            found += 1
            assert number.startswith("+992 00 "), prompt.id
    assert found > 0


def test_corpus_no_internal_i_breve(real_prompts: list[Prompt]) -> None:
    # Word-final -ӣ becomes -и- before a vowel, -ҳо or -ро (киштиро, мурғобиҳо).
    pattern = re.compile(r"ӣ(?=[\w])")
    bad = [p.id for p in real_prompts if pattern.search(p.text)]
    assert bad == []


def _git_available() -> bool:
    return shutil.which("git") is not None and (REPO_ROOT / ".git").exists()


@pytest.mark.skipif(not _git_available(), reason="git or a git checkout is unavailable")
@pytest.mark.parametrize(
    ("path", "ignored"),
    [
        ("recordings/spk1/s01/take.wav", True),
        ("recordings/spk1/s01/take.json", True),
        ("data/recording/tg/take.wav", True),
        ("data/recording/tg/session/take.flac", True),
        ("data/recording/tg/prompts/long.tsv", False),
        ("data/recording/tg/README.md", False),
        ("data/recording/tg/COVERAGE.md", False),
    ],
)
def test_gitignore_protects_recordings(path: str, ignored: bool) -> None:
    result = subprocess.run(
        ["git", "check-ignore", "-q", "--no-index", path],
        cwd=REPO_ROOT,
        capture_output=True,
        check=False,
    )
    assert result.returncode == (0 if ignored else 1)
