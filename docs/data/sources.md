---
title: Data sources
description: Candidate training data sources for MultiVoice with licenses, hours, and verification status.
---

# Data sources

Every dataset used to train released weights must appear here with a
verified license and status **before use**
([CONTRIBUTING.md](https://github.com/jaloliddinsb-a11y/tts/blob/main/CONTRIBUTING.md)). Status values:

- **verified** — license, availability, and hours checked by a
  maintainer; datasheet written.
- **to verify** — candidate; nothing may be used until verified.
- **blocked** — a specific unresolved question (for example legal
  review of audio provenance) forbids use for released weights until
  it is answered and recorded.
- **rejected** — fails the license allowlist or provenance rules.

No source is verified yet (Phase 0). Hours marked "unknown" are
genuinely unknown — this table never guesses. The strategy behind the
choices is in [data strategy](../explanation/data-strategy.md).

## Candidate sources

| Name | Language | Approx. hours | License | URL | Status | Notes |
|---|---|---|---|---|---|---|
| ManaTTS | fa | 114+ h, single speaker, 44.1 kHz (dataset card) | CC0 | <https://huggingface.co/datasets/MahtaFetrat/Mana-TTS> | to verify | Primary Persian transfer corpus ([ADR 0011](../adr/0011-tajik-asr-and-evaluation.md)); verify hours and terms before use |
| Mozilla Common Voice Persian | fa | 373 h validated / 444 h recorded, 4,675 speakers (Common Voice stats API, 2026-12-14) | CC0 | <https://commonvoice.mozilla.org/fa> | to verify | Availability must be re-verified at Mozilla Data Collective before use; re-check the release you download |
| Mozilla Common Voice Tajik | tg | 0.8 h validated / 1 h recorded, 11 speakers (Common Voice stats API, 2026-12-14) | CC0 | <https://commonvoice.mozilla.org/tg> | to verify | Availability must be re-verified at Mozilla Data Collective before use. Locale is open for contributions (4,035 sentences); too small for training, useful for eval diversity. Contributing recordings here also helps the whole Tajik ecosystem |
| Google FLEURS — Tajik subset | tg | 11.970 h decoded in `tg_tj` (3,138 clips) | CC-BY-4.0 | <https://huggingface.co/datasets/google/fleurs> | verified (availability); audit pending maintainer review | **Evaluation only — never training data for released weights** ([ADR 0011](../adr/0011-tajik-asr-and-evaluation.md)). Both Tajik ASRs trained on a corpus containing FLEURS material: contamination check before its numbers are trusted. [Datasheet and audit](https://github.com/jaloliddinsb-a11y/tts/tree/main/corpora/tg) |
| Peacockery/tajik-asr-corpus-v3 | tg | 1,071 h (dataset card): ~1,059 h YouTube (machine-labeled) + 11.8 h FLEURS `tg_tj` (gold) | CC-BY-4.0 (labels only) | <https://huggingface.co/datasets/Peacockery/tajik-asr-corpus-v3> | blocked | **Blocked for released weights** until legal review of the underlying YouTube audio; CC-BY-4.0 covers the labels only. Training corpus of both Tajik ASRs ([ADR 0011](../adr/0011-tajik-asr-and-evaluation.md)) |
| Google FLEURS — Persian subset | fa | ~12 h per language (dataset-wide average); exact hours to verify | CC-BY-4.0 | <https://huggingface.co/datasets/google/fleurs> | to verify | Transfer-language evaluation and fine-tuning |
| Mozilla Common Voice Russian | ru | large corpus; exact validated hours unknown | CC0 | <https://commonvoice.mozilla.org/ru> | to verify | Loanwords and code-switching coverage; availability re-verified at Mozilla Data Collective before use |
| Own studio recordings (preset voices) | tg | planned: 2–4 voices × 20–40 h each (estimate) | own release; signed release forms before recording | internal | to verify | Planned Phase 1–2; ordered only after the pilot voice passes |
| Tajik recording prompts v1 | tg | 0 h (60 texts) | Apache-2.0 (project drafts) | [Datasheet](https://github.com/jaloliddinsb-a11y/tts/tree/main/corpora/tg) | to verify | AI-generated drafts for native review before recording |
| Pilot voice | tg | planned: 1 speaker × 10–20 h (estimate) | own release; signed release form | internal | to verify | Planned Phase 1; validates recording chain and recipe before the full studio set. The same set is the adaptation data for both model families ([ADR 0010](../adr/0010-adapt-permissive-bases.md)) |
| Crowd-recorded voices (recording app) | tg | unknown | own release; consent terms must allow the release license | planned | to verify | Planned; same consent rules as studio recordings |

## Rules

- **Allowlist**: CC0, CC-BY 4.0, Apache-2.0, MIT, BSD, and similar
  permissive licenses. CC-BY-SA only with maintainer review of
  share-alike obligations. **Never** NC or ND licenses, or unclear
  provenance, for training released weights.
- **A license on labels is not a license on audio.** Datasets whose
  license covers annotations only (for example YouTube-derived speech)
  stay **blocked** until the underlying audio rights are legally
  reviewed and recorded.
- **Consent**: every recorded voice needs a signed release form before
  recording; the consent terms must allow the intended release license.
- **Datasheets**: every used dataset gets a datasheet
  ([template](datasheet-template.md)).
- **Verification** means: the source exists, the license text is read
  and recorded, hours are measured (not assumed), and a maintainer
  signs off in the PR that changes the status.
- Third-party model checkpoints are tracked separately in
  [third-party models](../legal/third-party-models.md).

## How to propose a source

Use the
[data contribution form](https://github.com/jaloliddinsb-a11y/tts/issues/new/choose),
then open a PR adding the row with status "to verify" and whatever is
known. Do not fill guessed hours or licenses; "unknown" is the correct
value until checked.
