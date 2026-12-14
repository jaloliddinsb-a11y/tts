---
title: Add a pronunciation
description: Contribute a Tajik pronunciation lexicon entry - TSV format, stress index, sources, and tests.
---

# Add a pronunciation

The pronunciation lexicon is one of the highest-impact, lowest-barrier
contributions to MultiVoice: it fixes names, loanwords, and stress
exceptions that rules get wrong. This guide shows how to add an entry.
Background on the rules and the phoneme set is in the
[Tajik text frontend](../explanation/tajik-text-frontend.md).

!!! note "Available in Phase 1"

    The lexicon file and test harness land with `multivoice-text` in
    Phase 1. The format below is the planned contract; commands are
    planned until then. You can already report errors via the
    pronunciation error issue form.

## Report or fix

- **Quick report**: open the
  [pronunciation error form](https://github.com/jaloliddinsb-a11y/tts/issues/new/choose)
  with the word, the wrong reading, and the correct reading.
- **Direct fix**: edit the lexicon and open a PR (branch
  `lexicon/short-topic`, commit `lexicon(text): ...`, DCO sign-off
  `git commit -s`). No RFC is needed for lexicon entries.

## Lexicon format

The lexicon is a TSV file (planned path
`packages/multivoice-text/src/multivoice_text/languages/tg/lexicon.tsv`)
with five tab-separated columns:

```text
word<TAB>phonemes<TAB>stress_index<TAB>source<TAB>notes
```

`<TAB>` stands for a single literal tab character (U+0009) in the real
file. Fields:

| Column | Meaning |
|---|---|
| `word` | the written Tajik Cyrillic form, NFC-normalized (ӣ ӯ ҳ ҷ қ ғ) |
| `phonemes` | space-separated IPA symbols from the shared phoneme set |
| `stress_index` | 0-based index of the stressed vowel within `phonemes`; empty if the entry carries no stress information |
| `source` | where the pronunciation comes from: `native-speaker`, `community`, or `publication` |
| `notes` | free text; for `publication`, cite it here; for loans, note whether Russian phonology applies |

### Example entries

Shown with `<TAB>` markers; replace each marker with one real tab when
editing the file.

```text
қалам<TAB>q a l a m<TAB>3<TAB>native-speaker<TAB>pen; final stress
китоб<TAB>k i t o b<TAB>3<TAB>native-speaker<TAB>book; final stress
ҳафт<TAB>h a f t<TAB>1<TAB>native-speaker<TAB>seven
```

In `қалам` the phonemes are `q a l a m`; index 3 is the second `a`,
the final vowel — matching the default final-stress rule. Entries are
most valuable where they **override** the default: names, loans with
Russian phonology, and stress exceptions.

!!! warning "Needs native-speaker review"

    If you are not a native Tajik speaker, mark `source` as
    `community` and say what your evidence is in `notes`. A native
    speaker reviews every entry before merge; do not guess stress.

## Add a test

Every entry needs a golden test case in the frontend's test data
(input text → expected normalized text → expected phonemes). Add a
sentence that uses the word in context, not just the bare word, so
stress and izofa behavior are covered:

```text
Input:    қалами ман
Expected: phonemes for «қалами ман» with stress on the final vowel of қалам and unstressed izofa -и
```

The exact test-data file format ships with the package; the PR
template asks for the test alongside the entry.

## Check your work

Planned commands (Phase 1):

```bash
uv run pytest packages/multivoice-text/tests -k lexicon
uv run python -m multivoice_text --explain "қалами ман"
```

`--explain` prints the per-token trace: lexicon hit, rules skipped,
stress assignment. If your entry is not picked up, check NFC
normalization of the written form and that the phonemes are in the
shared inventory.

## Review and merge

- A maintainer (and the frontend code owner) reviews; native-speaker
  review is required for Tajik entries.
- Keep PRs small: a handful of related entries plus tests.
- Add a `CHANGELOG.md` entry under `[Unreleased]` if the fix changes
  user-visible readings.
