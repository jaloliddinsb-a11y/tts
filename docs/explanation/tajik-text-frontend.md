---
title: Tajik text frontend
description: How multivoice-text normalizes Tajik text, maps it to phonemes, and assigns stress - with examples and known exceptions.
---

# Tajik text frontend

`multivoice-text` (planned, Phase 1) turns raw Tajik text into a
phoneme stream with stress and prosody marks. It is the first language
pack (`multivoice_text.languages.tg`) in a multilingual registry; the
same interface serves future languages
([how-to](../how-to/add-a-language.md)). This page explains the
pipeline and the linguistic rules behind it. The decision to make
rules plus a lexicon primary is
[ADR 0003](../adr/0003-tajik-frontend-rules-plus-lexicon.md).

!!! note "Linguistic review"

    Tajik orthography and stress have variation across speakers,
    registers, and descriptions. Statements that are uncertain or
    contested are marked with a "needs native-speaker review"
    admonition. Corrections from native speakers are welcome via the
    [pronunciation error form](https://github.com/jaloliddinsb-a11y/tts/issues/new/choose)
    or a lexicon PR ([how-to](../how-to/add-pronunciation.md)).

## Pipeline overview

```mermaid
flowchart TD
    input["Raw text (Tajik Cyrillic, tolerant of substitutes)"] --> nfc["Unicode NFC"]
    nfc --> chars["Character normalization<br/>Russian look-alikes"]
    chars --> tokens["Tokenization"]
    tokens --> norm["Normalization<br/>numbers, dates, money, units, abbreviations"]
    norm --> loan["Loanword detection<br/>Russian / English"]
    loan --> g2p["G2P: rules + lexicon<br/>optional neural for OOV"]
    g2p --> stress["Stress and prosody marks"]
    stress --> breaks["Phrase breaks"]
    breaks --> out["Phoneme stream (language-tagged IPA)"]
```

The public API exposes `normalize()`, `phonemize()`, and `explain()`.
`phonemize()` normalizes its input first, so numbers, dates, and money
are expanded before phonemization; the `LanguagePack.phonemize`
interface itself expects already-normalized text.
`explain()` returns a per-token trace (normalization steps, lexicon
hits, rules applied, stress assignment) for debugging.

## Input handling

### Unicode normalization

Input is normalized to NFC first. This matters for Tajik: ӣ (U+04E3)
and ӯ (U+04EF) have canonical decompositions to и/у plus a combining
macron (U+0304), so text typed on different keyboards compares equal
after NFC.

### Russian look-alike characters

Tajik Cyrillic adds ӣ ӯ ҳ ҷ қ ғ. Users typing on a Russian keyboard
often substitute the visually or positionally closest Russian letter.
The frontend tolerates these substitutes, but the six mappings below
are **ambiguous**: they are applied only when the lexicon or a language
model confirms the intended word, never blindly.

| Substitute | Intended | Example where the fix is right | Counterexample where blind fixing breaks the word |
|---|---|---|---|
| и → ӣ | тоҷики → тоҷикӣ | language name ends in stressed ӣ | китоби ман — the и is unstressed izofa, not ӣ |
| у → ӯ | дуст → дӯст | «friend» uses ӯ | буз («goat») legitimately uses у |
| х → ҳ | хона → хона | «house» uses ҳ (U+04B3), not х (U+0445) | хурд («small») legitimately uses х |
| ч → ҷ | чавоб → ҷавоб | «answer» uses ҷ, not ч | чой («tea») legitimately uses ч |
| к → қ | калам → қалам | «pen» uses қ | китоб («book») legitimately uses к |
| г → ғ | гулла → ғалла | «grain» uses ғ | гул («flower») legitimately uses г |

!!! warning "Needs native-speaker review"

    The ч → ҷ pair needs more verified minimal pairs from native
    speakers: many common words (чой, чарх, чашм) legitimately use ч,
    and the replacement must stay lexicon-gated.

Latin-transliterated input (for example `tojiki`, `khona`) is tolerated
on a best-effort basis through a transliteration table plus lexicon
lookup. Transliteration schemes vary and are ambiguous; this path is
lower-confidence than Cyrillic input.

!!! warning "Needs native-speaker review"

    The accepted Latin schemes and their mappings (for example
    `kh` → х or ҳ, `j` → ҷ or ж) must be fixed with native-speaker
    input before Phase 1 ships.

## Text normalization

Normalization expands non-word tokens into spoken Tajik. It is its own
sub-project with exhaustive tests and a dedicated code owner, because
fluent-but-wrong readings of numbers and money are the most damaging
frontend errors.

### Numbers

Cardinals are composed from the Tajik numeral words (як, ду, се, чор,
панҷ, шаш, ҳафт, ҳашт, нӯҳ, даҳ, ёздаҳ, дувоздаҳ, … бист, сӣ, чил,
панҷоҳ, шаст, ҳафтод, ҳаштод, навад, сад, ҳазор) with the conjunction
-у after consonants and -ю after vowels between groups.

| Input | Spoken form |
|---|---|
| 2026 | ду ҳазору бисту шаш |
| 15 | понздаҳ |
| 26 | бисту шаш |
| 1000 | як ҳазор |
| 14-ум (ordinal) | чордаҳум |

### Money

Amounts in сомонӣ and дирам are split into whole and fractional parts;
the decimal separator may be a comma or a dot.

| Input | Spoken form |
|---|---|
| 15,50 сомонӣ | понздаҳ сомонию панҷоҳ дирам |
| 2 сомонӣ | ду сомонӣ |
| 50 дирам | панҷоҳ дирам |

!!! warning "Needs native-speaker review"

    The joining of the two parts («сомонию панҷоҳ дирам»: сомонӣ +
    conjunction -ю after a vowel; some descriptions use -ву) and the
    handling of zero whole parts («0,50 сомонӣ») need confirmation of
    the most natural spoken form.

### Dates

Dates expand to day (ordinal) + month (genitive/izofa) + year.

| Input | Spoken form |
|---|---|
| 14.12.2026 | чордаҳуми декабри соли ду ҳазору бисту шаш |
| 01.01 | якуми январ |

!!! warning "Needs native-speaker review"

    Month names (декабр, январ, …), the use of «соли» before the year,
    and the ordinal + izofa chain («чордаҳуми декабри») must be
    verified against natural usage, including numeric-only dates
    where the intended reading is ambiguous.

### Units, abbreviations, Roman numerals

| Input | Spoken form | Note |
|---|---|---|
| 5 кг | панҷ килограмм | unit table, community-editable |
| 10 м | даҳ метр | «м» is ambiguous (метр vs миллион); context decides |
| ҶТ | ҷумҳурии тоҷикистон | abbreviation lexicon |
| XXI | бисту як | cardinal reading; ordinals in context (асри XXI → асри бисту якум) |

!!! warning "Needs native-speaker review"

    The abbreviation list, the expansion of «ҶТ», and century/ordinal
    readings of Roman numerals need native verification. Ambiguous
    abbreviations must stay context-gated, never expanded blindly.

### URLs and emails

URLs and emails are detected as tokens and read with a configurable
policy (for example, domain-only reading versus spelling out). The
default policy is fixed in Phase 1 with test coverage; spelling out
long URLs is rarely useful speech.

### Conventions awaiting native review

The readings below are project conventions chosen for determinism and
testability, not certain norms. They are implemented and tested; native
speakers are asked to confirm or correct them via the pronunciation
error form or a lexicon PR:

| Topic | Convention | Open question |
|---|---|---|
| Decimals | 1-3 fractional digits are read as a fraction after «бутуну» with даҳум / садум / ҳазорум; more than 3 fractional digits are read digit by digit («3,14159» → се бутуну як чор як панҷ нӯҳ) | the most natural spoken form for long fractions |
| Ambiguous grouping | a single comma/dot group («1,000») is read as a decimal; two or more groups («1,000,000») as one whole number | regional usage of comma vs dot grouping |
| Time | «12:00» → соати дувоздаҳ (соати is not repeated after соати/соат); «12:30» → дувоздаҳу сӣ дақиқа | whether minute readings should also carry «соати» |
| Phones | «плюс» followed by the written groups read as numbers; groups with leading zeros are read digit by digit | natural group rhythm and pauses |
| Ordinal of 3 | «3-юм» → сеюм | севум is the competing form |
| Fractions | a/b with 1 <= a < b <= 10 is read «аз B A ҳисса» (1/2 → аз ду як ҳисса, 3/4 → аз чор се ҳисса); all other fractions stay verbatim | whether the «аз … ҳисса» construction is the natural spoken form, and how larger or improper fractions should be read |

## Loanwords

Russian and English loanwords are detected (lexicon first, then
heuristics) and keep **Russian phonology** where the word is a Russian
loan: vowel reduction and Russian stress patterns are preserved rather
than re-read with Tajik rules. Examples: «телефон», «компютер».
Code-switched Russian phrases inside Tajik text take the same path.

!!! warning "Needs native-speaker review"

    The boundary is gradual: many Russian loans are fully nativized in
    everyday Tajik speech and are pronounced with Tajik phonology.
    The lexicon must record, per word, whether Russian phonology
    applies; the default for unlisted loans needs native input.

## Phoneme inventory

The frontend emits a shared, language-tagged IPA-based phoneme set.
Tajik Cyrillic is near-phonemic, so the core mapping is one letter to
one phoneme, with iotation for е ё ю я and a glottal stop for ъ.

| Letter | IPA | Notes |
|---|---|---|
| а | a | open vowel; realization varies by context |
| б | b | |
| в | v | |
| г | ɡ | |
| ғ | ʁ | voiced uvular fricative; some descriptions use ɣ |
| д | d | |
| е | e, je | je word-initially, after vowels, and after ъ; e after consonants |
| ё | jɔ | |
| ж | ʒ | |
| з | z | |
| и | i | |
| ӣ | i (+ stress) | orthographic stress marker on final и; not a separate phoneme |
| й | j | |
| к | k | |
| қ | q | voiceless uvular stop |
| л | l | |
| м | m | |
| н | n | |
| о | ɔ | from historical long ā; realization ɔ ~ o |
| п | p | |
| р | r | trill |
| с | s | |
| т | t | |
| у | u | |
| ӯ | u (+ stress) | historically a distinct vowel; merged with у in most modern speech |
| ф | f | |
| х | x | voiceless velar fricative |
| ҳ | h | voiceless glottal fricative |
| ч | tʃ | |
| ҷ | dʒ | |
| ш | ʃ | |
| ъ | ʔ | glottal stop (ayn), in Arabic-origin loans |
| э | e | |
| ю | ju | |
| я | ja | |

!!! warning "Needs native-speaker review"

    Three inventory claims need confirmation: the realization of а
    (a vs æ by context), the value of ғ (ʁ vs ɣ) and о (ɔ vs o) across
    speakers, and the treatment of ӣ/ӯ. This page treats ӣ and ӯ as
    stress hints over /i/ and /u/ rather than separate phonemes,
    following modern standard usage where they are often written и/у;
    descriptions of Tajik differ on this point.

Tajik has **no native digraphs**: every letter above maps
independently. Russian loanwords may contain letters outside the Tajik
alphabet; they are handled by the loanword path with Russian values:

| Letter | IPA (Russian) | Notes |
|---|---|---|
| ц | ts | loanwords only |
| щ | ɕː | loanwords only; often nativized to ʃ in Tajik speech |
| ы | ɨ | loanwords only |
| ь | (no sound) | palatalizes the preceding consonant |

!!! warning "Needs native-speaker review"

    How far Russian loanword phonology (vowel reduction, щ, ы,
    palatalization) is preserved in natural Tajik speech varies by
    speaker and register; the loanword policy needs native validation.

## G2P architecture

!!! note "Accepted decision: graphemes are the primary model input"

    The primary model input is normalized Tajik graphemes (BPE-tokenized
    text). The IPA G2P described on this page is an optional
    pronunciation-override layer: it supplies corrections for names,
    loanwords, and stress on top of the grapheme input, rather than
    being the default representation fed to the model.

- **Rule-based core**: letter-to-phoneme rules over the normalized
  text, including iotation and loanword handling.
- **Pronunciation lexicon**: a community-editable TSV/YAML dictionary
  that overrides rules for names, loans, and exceptions. Entries are
  contributed via PRs ([how-to](../how-to/add-pronunciation.md)).
- **Optional neural G2P**: a small ByT5-small fine-tune for
  out-of-vocabulary words, added only if it shows measured gains over
  rules + lexicon. It is not a dependency of the core pipeline.

## Stress and prosody

Tajik stress is **mostly word-final**. The frontend assigns final
stress by default and applies these exceptions:

- **Enclitics do not attract stress**: -ам (1st person), -ӣ (2nd
  person / indefinite), -ро (definite object), -у/-ю (and). Stress
  stays on the stem: «китобро» → кито́бро, «хонаам» → хона́ам.
- **Izofa -и is unstressed**: «китоби хуб» → кито́би хуб. The izofa
  links nouns to modifiers and possessors; it never carries stress.
- **Verbal prefixes ме-, на-, би-** take the stress in the current
  implementation (ме́равам, на́рафт); descriptions differ — see the
  review note below.

!!! warning "Needs native-speaker review"

    Prefix stress is described inconsistently in the literature:
    some descriptions stress the negative prefix на- (на́рафт), while
    the architecture brief treats ме-/на-/би- as unstressed. The
    enclitic list (-ам, -ӣ, -ро, -у) also needs confirmation of
    completeness (for example -анд, -ед, -ем verbal endings). These
    rules must be validated by native speakers and encoded as lexicon
    entries or tested rules before release.

Prosody marks and **phrase breaks** are derived from punctuation,
conjunctions, and phrase length; they condition the duration predictor
and the model's pause behavior.

## User overrides: SSML subset and the stress marker

Users can override the frontend with a small SSML subset:

| Element | Purpose |
|---|---|
| `<sub alias="...">` | replace the spoken form of a span |
| `<phoneme alphabet="ipa" ph="...">` | force a pronunciation |
| `<break time="300ms"/>` | insert a pause |
| `<emphasis level="...">` | mark emphasis |

Example:

```xml
<speak>
  Соли <sub alias="ду ҳазору бисту шаш">2026</sub>
  <break time="300ms"/>
  <phoneme alphabet="ipa" ph="muroˈdova">Муродова</phoneme>
  <emphasis level="strong">салом</emphasis>
</speak>
```

Outside SSML, a `+` after a syllable's vowel marks that syllable as
stressed, overriding the default: «Муро+дова» stresses the syllable
preceding the `+`. This is the lightweight path for fixing names in
plain text; the same fix can be contributed permanently to the lexicon.
The IPA and stress values in the examples above illustrate the syntax;
actual pronunciations come from the lexicon or native-speaker review.

## Status and testing

The frontend is planned (Phase 1). Normalization and G2P are rule-heavy
and must be exhaustively tested: golden tests map input text → expected
normalized text → expected phonemes, stored as data files that anyone
can extend via PR. The coverage target for `multivoice-text` is 85%
(see [code style](../contributing/code-style.md)).
