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
- **rejected** — fails the license allowlist or provenance rules.

No source is verified yet (Phase 0). Hours marked "unknown" are
genuinely unknown — this table never guesses. The strategy behind the
choices is in [data strategy](../explanation/data-strategy.md).

## Candidate sources

| Name | Language | Approx. hours | License | URL | Status | Notes |
|---|---|---|---|---|---|---|
| Mozilla Common Voice Persian | fa | 373 h validated / 444 h recorded, 4,675 speakers (Common Voice stats API, 2026-12-14) | CC0 | <https://commonvoice.mozilla.org/fa> | verified | Main transfer-language corpus; re-check the release you download |
| Mozilla Common Voice Tajik | tg | 0.8 h validated / 1 h recorded, 11 speakers (Common Voice stats API, 2026-12-14) | CC0 | <https://commonvoice.mozilla.org/tg> | verified | Locale is open for contributions (4,035 sentences); too small for training, useful for eval diversity. Contributing recordings here also helps the whole Tajik ecosystem |
| Google FLEURS — Tajik subset | tg | unknown (config `tg_tj` has train/validation/test splits) | CC-BY-4.0 | <https://huggingface.co/datasets/google/fleurs> | verified (availability); hours to measure | Presence of config `tg_tj` verified via the Hugging Face datasets-server API on 2026-12-14 |
| Google FLEURS — Persian subset | fa | ~12 h per language (dataset-wide average); exact hours to verify | CC-BY-4.0 | <https://huggingface.co/datasets/google/fleurs> | to verify | Transfer-language evaluation and fine-tuning |
| Mozilla Common Voice Russian | ru | large corpus; exact validated hours unknown | CC0 | <https://commonvoice.mozilla.org/ru> | to verify | Loanwords and code-switching coverage |
| Own studio recordings (preset voices) | tg | planned: 2–4 voices × 20–40 h each (estimate) | own release; signed release forms before recording | internal | to verify | Planned Phase 1–2; ordered only after the pilot voice passes |
| Pilot voice | tg | planned: 1 speaker × 10–20 h (estimate) | own release; signed release form | internal | to verify | Planned Phase 1; validates recording chain and recipe before the full studio set |
| Crowd-recorded voices (recording app) | tg | unknown | own release; consent terms must allow the release license | planned | to verify | Planned; same consent rules as studio recordings |

## Rules

- **Allowlist**: CC0, CC-BY 4.0, Apache-2.0, MIT, BSD, and similar
  permissive licenses. CC-BY-SA only with maintainer review of
  share-alike obligations. **Never** NC or ND licenses, or unclear
  provenance, for training released weights.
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
