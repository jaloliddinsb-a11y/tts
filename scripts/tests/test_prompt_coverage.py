import json
from pathlib import Path

import pytest

from multivoice_text.languages.tg.phonemes import INVENTORY
from scripts.prompt_coverage import (
    HEADER,
    Prompt,
    analyze,
    greedy_select,
    load_prompts,
    main,
    render_json,
    render_markdown,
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
