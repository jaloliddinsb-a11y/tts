from pathlib import Path

import pytest

from multivoice_text.errors import LexiconError
from multivoice_text.languages.tg.lexicon import default_lexicon_path, load_lexicon


def test_default_lexicon_loads() -> None:
    entries = load_lexicon(default_lexicon_path())
    assert len(entries) >= 20
    assert entries["тоҷикӣ"].stress_index == 5
    assert entries["компютер"].phonemes == ("k", "ɔ", "m", "p", "ju", "t", "e", "r")
    assert entries["компютер"].stress_index == 4
    assert entries["қалам"].phonemes == ("q", "a", "l", "a", "m")


def _write(tmp_path: Path, content: str) -> Path:
    path = tmp_path / "lexicon.tsv"
    path.write_text(content, encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("content", "line"),
    [
        ("салом\ts a l ɔ m\t3\n", 1),
        ("салом\ts a l X m\t3\tnative-speaker\t\n", 1),
        ("салом\ts a l ɔ m\tx\tnative-speaker\t\n", 1),
        ("салом\ts a l ɔ m\t99\tnative-speaker\t\n", 1),
        ("салом\ts a l ɔ m\t0\tnative-speaker\t\n", 1),
        ("салом\ts a l ɔ m\t3\tguess\t\n", 1),
        ("\ts a\t0\tnative-speaker\t\n", 1),
        ("салом\t\t3\tnative-speaker\t\n", 1),
        (
            "салом\ts a l ɔ m\t3\tnative-speaker\t\nсалом\ts a l ɔ m\t3\tnative-speaker\t\n",
            2,
        ),
        ("# comment\n\nсалом\ts a l ɔ m\t3\tguess\t\n", 3),
    ],
)
def test_lexicon_errors_name_lines(tmp_path: Path, content: str, line: int) -> None:
    path = _write(tmp_path, content)
    with pytest.raises(LexiconError, match=f"line {line}"):
        load_lexicon(path)


def test_comments_and_blank_lines_skipped(tmp_path: Path) -> None:
    path = _write(tmp_path, "# header\n\nсалом\ts a l ɔ m\t3\tnative-speaker\thello\n")
    entries = load_lexicon(path)
    assert list(entries) == ["салом"]


def test_empty_stress_allowed(tmp_path: Path) -> None:
    path = _write(tmp_path, "салом\ts a l ɔ m\t\tnative-speaker\t\n")
    assert load_lexicon(path)["салом"].stress_index is None


def test_word_is_nfc_normalized(tmp_path: Path) -> None:
    path = _write(tmp_path, "тоҷики\u0304\tt ɔ dʒ i k i\t5\tnative-speaker\t\n")
    assert "тоҷикӣ" in load_lexicon(path)
