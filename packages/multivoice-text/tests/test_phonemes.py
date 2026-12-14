import pytest

from multivoice_text.languages.tg.phonemes import phonemize, phonemize_word


@pytest.mark.parametrize(
    ("word", "expected"),
    [
        ("салом", ["s", "a", "l", "ɔ", "m"]),
        ("китоб", ["k", "i", "t", "ɔ", "b"]),
        ("тоҷикӣ", ["t", "ɔ", "dʒ", "i", "k", "i"]),
        ("дӯст", ["d", "u", "s", "t"]),
        ("қалам", ["q", "a", "l", "a", "m"]),
        ("ғалла", ["ʁ", "a", "l", "l", "a"]),
        ("ҳафт", ["h", "a", "f", "t"]),
        ("чой", ["tʃ", "ɔ", "j"]),
        ("ҷавоб", ["dʒ", "a", "v", "ɔ", "b"]),
        ("шаҳр", ["ʃ", "a", "h", "r"]),
        ("ъ", ["ʔ"]),
        ("як", ["ja", "k"]),
        ("ёр", ["jɔ", "r"]),
        ("юг", ["ju", "ɡ"]),
        ("е", ["je"]),
        ("бе", ["b", "e"]),
        ("ае", ["a", "je"]),
        ("съезд", ["s", "ʔ", "je", "z", "d"]),
        ("цыган", ["ts", "ɨ", "ɡ", "a", "n"]),
        ("соль", ["s", "ɔ", "l"]),
        ("щит", ["ɕː", "i", "t"]),
        ("Муро+дова", ["m", "u", "r", "ɔ", "d", "ɔ", "v", "a"]),
    ],
)
def test_phonemize_word(word: str, expected: list[str]) -> None:
    assert phonemize_word(word) == expected


def test_phonemize_two_words() -> None:
    assert phonemize("салом ҷаҳон") == [
        ["s", "a", "l", "ɔ", "m"],
        ["dʒ", "a", "h", "ɔ", "n"],
    ]


def test_phonemize_ignores_punctuation_and_digits() -> None:
    assert phonemize("Салом, ҷаҳон! 42") == [
        ["s", "a", "l", "ɔ", "m"],
        ["dʒ", "a", "h", "ɔ", "n"],
    ]


def test_phonemize_keeps_stress_marked_word_whole() -> None:
    assert phonemize("Муро+дова") == [["m", "u", "r", "ɔ", "d", "ɔ", "v", "a"]]
