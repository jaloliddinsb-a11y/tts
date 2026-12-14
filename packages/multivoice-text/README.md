# multivoice-text

Multilingual text frontend for MultiVoice: normalization, G2P, and
stress. Tajik (`tg`) is the first language pack; the registry makes the
frontend language-pluggable from day one.

Pure Python, no runtime dependencies.

## Usage

```python
from multivoice_text import Frontend

frontend = Frontend(language="tg")
result = frontend.process("Соли 2026 — 15,50 сомонӣ.")
print(result.text)  # spoken-form text
print(result.phonemes)  # per-word IPA phoneme lists
print(result.stress)  # per-word stressed vowel index
print(frontend.explain("Салом, ҷаҳон!"))
```

CLI:

```bash
uv run python -m multivoice_text --explain "қалами ман"
```

## MVP scope

Implemented: NFC and look-alike character normalization, cardinals
(0 … 999_999_999_999), decimals (tenths/hundredths), money
(сомонӣ / дирам), percents, units after numbers, common abbreviations,
rule-based G2P with iotation, stress (final default, enclitics, izofa,
verbal prefixes, `+` marker, lexicon overrides), and a validated
community lexicon (`src/multivoice_text/languages/tg/data/lexicon.tsv`).

Planned (see the docs): dates, Roman numerals, URLs/emails, loanword
phonology, optional neural G2P, SSML subset, phrase breaks.

## Adding a language

Implement the `LanguagePack` protocol (`multivoice_text.base`) in
`multivoice_text/languages/<code>/` and register it in
`multivoice_text/registry.py`. See `docs/how-to/add-a-language.md`.

## Contributing pronunciations

Lexicon entries are the highest-impact contribution; see
`docs/how-to/add-pronunciation.md`. Numeral words live in one dictionary
(`languages/tg/numbers.py`, `VOCABULARY`) so native speakers can fix
them in one place.
