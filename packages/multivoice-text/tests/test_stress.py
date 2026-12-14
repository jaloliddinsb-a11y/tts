import pytest

from multivoice_text.languages.tg import TajikPack
from multivoice_text.languages.tg.stress import stress_index


@pytest.mark.parametrize(
    ("word", "expected"),
    [
        ("китоб", 3),
        ("салом", 3),
        ("хона", 3),
        ("меравам", 1),
        ("нарафт", 1),
        ("биравад", 1),
        ("мева", 3),
        ("дам", 1),
        ("Муро+дова", 3),
        ("са+лом", 1),
        ("салом+", 3),
        ("ът", -1),
    ],
)
def test_stress_index(word: str, expected: int) -> None:
    assert stress_index(word) == expected


@pytest.mark.parametrize(
    ("word", "expected"),
    [
        ("китобро", 3),
        ("хонаам", 3),
        ("хонааш", 3),
        ("рафтам", 1),
        ("китоби", 3),
        ("китобу", 3),
    ],
)
def test_enclitic_stress_requires_lexicon_stem(word: str, expected: int) -> None:
    lexicon = {"китоб": 3, "хона": 3, "рафт": 1}
    assert stress_index(word, lexicon) == expected


@pytest.mark.parametrize(
    ("word", "expected"),
    [
        ("китобро", 6),
        ("хонаам", 4),
        ("рафтам", 4),
        ("муҳаббат", 6),
        ("иродат", 4),
        ("мактабӣ", 6),
        ("мардӣ", 4),
    ],
)
def test_no_lexicon_stem_keeps_final_stress(word: str, expected: int) -> None:
    assert stress_index(word) == expected


@pytest.mark.parametrize(
    ("word", "expected"),
    [
        ("муҳаббат", 6),
        ("иродат", 4),
        ("мактабӣ", 6),
    ],
)
def test_pack_lexicon_does_not_strip_false_enclitics(word: str, expected: int) -> None:
    assert TajikPack().stress_index(word) == expected


def test_lexicon_override() -> None:
    assert stress_index("компютер") == 6
    assert stress_index("компютер", {"компютер": 4}) == 4


def test_marker_wins_over_lexicon() -> None:
    assert stress_index("компю+тер", {"компютер": 4}) == 4
    assert stress_index("ко+мпютер", {"компютер": 4}) == 1


@pytest.mark.parametrize(
    ("word", "expected"),
    [
        ("тоҷикӣ", 5),
        ("компютер", 4),
        ("қалам", 3),
        ("Муродова", 3),
        ("телефон", 5),
    ],
)
def test_pack_lexicon_stress(word: str, expected: int) -> None:
    assert TajikPack().stress_index(word) == expected
