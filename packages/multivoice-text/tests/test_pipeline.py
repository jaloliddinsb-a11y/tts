from multivoice_text import Frontend, explain, normalize, phonemize


def test_process_greeting() -> None:
    result = Frontend().process("Салом, ҷаҳон!")
    assert result.text == "Салом, ҷаҳон!"
    assert result.words == ["Салом", "ҷаҳон"]
    assert result.phonemes == [
        ["s", "a", "l", "ɔ", "m"],
        ["dʒ", "a", "h", "ɔ", "n"],
    ]
    assert result.stress == [3, 3]


def test_process_expands_numbers() -> None:
    result = Frontend().process("Соли 2026")
    assert result.text == "Соли ду ҳазору бисту шаш"
    assert result.words == ["Соли", "ду", "ҳазору", "бисту", "шаш"]
    assert len(result.phonemes) == len(result.words)
    assert len(result.stress) == len(result.words)


def test_process_money() -> None:
    result = Frontend().process("15,50 сомонӣ")
    assert result.text == "понздаҳ сомонию панҷоҳ дирам"


def test_process_stress_marker() -> None:
    result = Frontend().process("Муро+дова")
    assert result.words == ["Муро+дова"]
    assert result.stress == [3]


def test_explain_trace() -> None:
    trace = Frontend().explain("Салом")
    assert "normalized: Салом" in trace
    assert "lexicon" in trace
    assert "stress=3" in trace


def test_explain_rules_origin() -> None:
    trace = Frontend().explain("қалами ман")
    assert "қалами" in trace
    assert "rules" in trace


def test_process_idempotent() -> None:
    frontend = Frontend()
    once = frontend.process("Соли 2026 — 15,50 сомонӣ.")
    twice = frontend.process(once.text)
    assert twice.text == once.text


def test_module_level_api() -> None:
    assert normalize("15") == "понздаҳ"
    assert phonemize("салом") == [["s", "a", "l", "ɔ", "m"]]
    assert "normalized:" in explain("Салом")


def test_phonemize_expands_numbers() -> None:
    assert phonemize("Ман 25 сомонӣ дорам.") == [
        ["m", "a", "n"],
        ["b", "i", "s", "t", "u"],
        ["p", "a", "n", "dʒ"],
        ["s", "ɔ", "m", "ɔ", "n", "i"],
        ["d", "ɔ", "r", "a", "m"],
    ]


def test_phonemize_expands_dates() -> None:
    phonemes = phonemize("15.12.2026")
    assert len(phonemes) == 7
    assert phonemes[0] == ["p", "ɔ", "n", "z", "d", "a", "h", "u", "m", "i"]


def test_phonemize_expands_decimals() -> None:
    phonemes = phonemize("3,5 кг")
    assert len(phonemes) == 5
    assert phonemes[0] == ["s", "e"]
    assert phonemes[-1] == ["k", "i", "l", "ɔ", "ɡ", "r", "a", "m", "m"]


def test_phonemize_expands_percent() -> None:
    assert phonemize("50%") == [
        ["p", "a", "n", "dʒ", "ɔ", "h"],
        ["f", "ɔ", "i", "z"],
    ]


def test_phonemize_expands_units() -> None:
    assert phonemize("10 км") == [
        ["d", "a", "h"],
        ["k", "i", "l", "ɔ", "m", "e", "t", "r"],
    ]


def test_phonemize_matches_frontend() -> None:
    text = "Соли 2026 — 15,50 сомонӣ, 50% ва 3,5 кг."
    assert phonemize(text) == Frontend().process(text).phonemes
