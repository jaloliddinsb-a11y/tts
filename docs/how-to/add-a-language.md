---
title: Add a language
description: Add a new language pack to MultiVoice - LanguagePack interface, phoneme set, lexicon, data, golden test set, and the RFC-light process.
---

# Add a language

MultiVoice is multilingual by design: Tajik is the first language pack,
not a special case. This guide walks through adding a language, from
proposal to a released voice. The architecture context is in
[architecture](../explanation/architecture.md); the Tajik pack
(`multivoice_text.languages.tg`) is the reference implementation
([frontend explanation](../explanation/tajik-text-frontend.md)).

!!! note "Available in Phase 1"

    The language-pack interface ships with `multivoice-text` in
    Phase 1. The process below is the planned contract.

## Step 1: Propose (RFC-light)

Open an issue proposing the language: BCP 47 tag, speaker population,
available data (with licenses), and who can do native-speaker review.
A maintainer triages it:

- **RFC-light path** (default): the issue plus a short design note is
  enough; a maintainer approves the plan before you start.
- **Full [RFC](https://github.com/jaloliddinsb-a11y/tts/blob/main/rfcs/README.md)** is required if the language
  needs new symbols in the shared phoneme set, changes public frontend
  behavior, or changes the API/MCP surface — those are cross-cutting,
  hard-to-reverse changes.

A language cannot ship without at least one committed native-speaker
reviewer.

## Step 2: Implement the language pack

Create `multivoice_text.languages.<code>` implementing the
`LanguagePack` interface (planned shape):

```python
class LanguagePack:
    code: str  # BCP 47, e.g. "tg"

    def normalize(self, text: str) -> str:
        """Expand numbers, dates, money, units, abbreviations."""

    def phonemize(self, text: str) -> list[str]:
        """Normalized text to language-tagged IPA phonemes."""

    def stress(self, phonemes: list[str]) -> list[str]:
        """Assign stress and prosody marks."""

    @property
    def lexicon(self) -> Lexicon:
        """Community-editable pronunciation dictionary."""
```

Register the pack in the language registry; the frontend selects it
from the `language` parameter (BCP 47, default `tg`).

## Step 3: Extend the phoneme set (only if needed)

The phoneme set is shared and language-tagged. Reuse existing IPA
symbols wherever possible; add new symbols only through the full RFC
process. A phoneme-set change bumps the **major version** (SemVer) and
requires re-validating existing languages' golden tests.

## Step 4: Build the lexicon and normalization rules

- Lexicon: the same five-column TSV format as Tajik
  ([add a pronunciation](add-pronunciation.md)).
- Normalization is its own sub-project per language: numbers, dates,
  money, units, abbreviations, with exhaustive tests and a named code
  owner. Do not ship a language whose number readings are untested.
- Stress rules: document the default and every exception, with native
  review; mark uncertain claims for review rather than guessing.

## Step 5: Verify data and record consent

Before any training:

- List every candidate source in [data sources](../data/sources.md)
  with license, hours (or "unknown"), and status; verify before use.
- Write a [datasheet](../data/datasheet-template.md) per dataset.
- Record a pilot voice (one speaker) with a signed release form and
  measure quality before ordering studio recordings
  ([data strategy](../explanation/data-strategy.md)).

## Step 6: Build the golden test set

Each language needs its own golden test set (~1–2 hours, estimate):
numbers, dates, money, loanwords, language-specific morphology, names,
long sentences — with consenting native annotators. It is published as
`multivoice/multivoice-golden-testset-<code>` on Hugging Face Hub.
Evaluation ASR must be independent of cleaning ASR for that language.

## Step 7: Train and pass the eval gate

Models take a `language` token/embedding; fine-tune from the shared
multilingual base with the language's data, using the resumable Colab
recipes ([train on Colab](train-on-colab.md)). Release requires the
[eval gate](../reference/evaluation.md): automatic metrics plus human
MOS/SMOS with **native raters of that language**. Automatic metrics
alone never release a language.

## Step 8: Ship the surface

- API and MCP accept the new `language` tag; voices list their
  supported `languages`.
- Model card with HF metadata `language: [<code>]`
  ([release guide](release-to-hugging-face.md)).
- Docs: a frontend explanation page for the language, translations
  where reviewers exist; native review before merge.

## Checklist

- [ ] RFC-light approval (or full RFC for phoneme-set changes).
- [ ] Language pack implements the interface; registered.
- [ ] Lexicon + normalization tests; code owner named.
- [ ] Sources verified; datasheets; consent forms.
- [ ] Golden test set with native annotators.
- [ ] Eval gate passed with native raters; model card complete.
- [ ] API/MCP/docs updated in the same PR series.
