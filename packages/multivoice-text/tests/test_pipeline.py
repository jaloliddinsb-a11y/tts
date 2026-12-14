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
