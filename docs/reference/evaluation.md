---
title: Evaluation
description: MultiVoice evaluation metrics, human protocols, golden test set composition, and release gates (initial targets).
---

# Evaluation

MultiVoice releases models only through an evaluation gate: automatic
metrics plus human evaluation by native raters. This page defines the
metrics, protocols, and gates. All thresholds are **initial targets**,
to be calibrated after the first measured releases — none is a
measured result.

!!! note "Available in Phase 1"

    The eval suite ships in Phase 1. No model has been evaluated yet.

## Automatic metrics

### Intelligibility — CER

Character error rate of an **independent Tajik ASR** transcribing the
synthesized audio against the input text:

```text
CER = (substitutions + deletions + insertions) / reference characters
```

- **Whisper is not used to judge Tajik**: its published FLEURS WER for
  Tajik is [85.8% (large-v2)](https://arxiv.org/abs/2212.04356)
  ([ADR 0011](../adr/0011-tajik-asr-and-evaluation.md)).
- The Tajik ASRs are
  [alphacep/vosk-model-tajik](https://huggingface.co/alphacep/vosk-model-tajik)
  and
  [Peacockery/omni-ctc-300m-tajik](https://huggingface.co/Peacockery/omni-ctc-300m-tajik)
  (both Apache-2.0). Their published FLEURS Tajik WERs — 12.43% (Vosk)
  and 17.17% (omni-ctc), reported by the model authors on their cards —
  set expectations: the Tajik metric floor is high, so small quality
  differences need paired human CMOS to resolve. **The ASR used for
  cleaning or rewards is never the ASR used for the reported CER**:
  one cleans, the other reports; the assignment is fixed per release
  and recorded in the model card.
- **The ground-truth CER floor is always published beside our CER**:
  the evaluation ASR transcribes the reference recordings of the same
  texts, and that error rate is reported next to the synthesized-audio
  CER. It separates model errors from ASR errors.
- **Contamination check before FLEURS numbers are trusted**: both
  Tajik ASRs were trained on
  [tajik-asr-corpus-v3](https://huggingface.co/datasets/Peacockery/tajik-asr-corpus-v3),
  which contains FLEURS `tg_tj` material. FLEURS results are reported
  only with an explicit contamination check; the golden test set is
  the primary evaluation.
- Reported per category (numbers, dates, money, loanwords, izofa,
  names, long sentences), not only as an average.

### Speaker similarity — SECS

Cosine similarity between speaker-encoder embeddings (WavLM-TDNN or
the shared ECAPA encoder) of the reference prompt and the synthesized
audio. Used for cloning quality and consent verification calibration.

### Quality — UTMOS / DNSMOS (informative only)

Predicted mean opinion score and signal quality. These are screening
and regression signals, **never release criteria and never training
rewards or gates** ([ADR 0010](../adr/0010-adapt-permissive-bases.md)):
they are biased against low-resource languages and unseen voices.
Published by others: a pre-registered panel of five MOS predictors
agreed with human rankings on only 1 of 13 same-voice comparisons
([Spero-1](https://arxiv.org/html/2612.08475v1)).

### Efficiency — RTF and first-packet latency

- `RTF = synthesis wall time / audio duration` (lower is better),
  reported with hardware, batch size, and NFE.
- First-packet latency: time from request to first audio chunk,
  reported as p50/p95 with warm/cold state. Architecture targets:
  < 300 ms first audio (flow, L4/A10-class, warm) and p95 ≤ 400 ms
  first byte at the API edge — targets to be confirmed by benchmark.

### Rendered audio quality

- ViSQOL plus a paired listening test that decides between the native
  48 kHz path and the BWE fallback (neither may degrade versus the
  base-rate original; [audio quality](../explanation/audio-quality.md)).
- Mono-compatibility of stereo renders (sum-to-mono check for
  cancellation and level shifts).
- Loudness conformance (EBU R128 targets).

## Human protocols

Native Tajik raters; raters are consenting, compensated annotators,
never the model authors alone. Protocol parameters below are initial
protocol defaults, adjustable after the first pilot.

| Protocol | Scale | Question | Use |
|---|---|---|---|
| MOS (ACR) | 1–5 | "Rate naturalness" | release gate |
| CMOS | −3…+3 | "A vs B, which is better and by how much" | model comparisons (e.g. HD vs flow) |
| SMOS | 1–5 | "Same speaker as the reference?" | cloning similarity |

Initial protocol defaults: at least 10 native raters; at least 20
utterances per condition, balanced across golden-set categories;
raters hear each item once; attention checks included; report mean
with 95% confidence intervals and rater count. Listening conditions
(headphones, quiet environment) are stated in the report.

## Golden test set

~1–2 hours (estimate), independent of training data, with consenting
annotators. Composition per language (Tajik first):

| Category | Covers |
|---|---|
| Numbers | cardinals, ordinals, large numbers, decimals |
| Dates | numeric and written formats |
| Money | сомонӣ / дирам, fractions |
| Loanwords | Russian phonology, code-switching |
| Izofa | unstressed -и chains |
| Names | personal and place names, stress exceptions |
| Long sentences | phrase breaks, prosody over length |

Published as `multivoice/multivoice-golden-testset-tg` on Hugging Face
Hub; versioned, with a datasheet. Test items never enter training.
FLEURS `tg_tj` is evaluation only — never training data for released
weights — and its numbers require the contamination check described
above ([ADR 0011](../adr/0011-tajik-asr-and-evaluation.md)).

## Release gates (initial targets)

A model release requires **all** of:

| Gate | Initial target | Kind |
|---|---|---|
| CER on golden set (independent Tajik ASR) | ≤ 10% overall, no category > 20% | automatic, initial target |
| Ground-truth CER floor | published beside every reported CER | hard requirement |
| SECS for cloning | ≥ 0.65 cosine vs reference | automatic, initial target |
| Human MOS | ≥ 3.8 / 5 with native raters | human, release gate |
| Human SMOS (cloning) | ≥ 3.5 / 5 | human, release gate |
| RTF (flow, L4-class) | ≤ 0.5 | efficiency target |
| First audio (flow, warm) | p95 ≤ 400 ms at edge | efficiency target |
| Watermark | detectable on 100% of sampled outputs | hard requirement |
| Model card + datasheets + provenance | complete | hard requirement |

These numbers are starting points chosen before measurement; after
the first release they are recalibrated against measured baselines
and the change is recorded in an ADR or RFC. Human evaluation is the
decisive gate: a model that hits automatic targets but fails native
MOS does not ship.

## CI gating and rollout

- Model release CI runs the eval suite on the golden set; gate failure
  blocks the release workflow
  ([release guide](../how-to/release-to-hugging-face.md)).
- Frontend changes run golden frontend tests (input → normalized
  graphemes → optional pronunciation overrides) on every PR.
- Cloud rollouts are canary with rollback criteria: CER regression on
  sampled traffic, latency regression, or abuse reports trigger
  rollback to the previous model version.
