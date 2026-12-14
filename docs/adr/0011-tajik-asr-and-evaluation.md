# ADR 0011: Tajik ASR for cleaning and evaluation

- **Status:** accepted
- **Date:** 2026-12-14
- **Decision-makers:** @jaloliddinsb-a11y (Lead Maintainer)
- **Consulted:** SOTA research review
  ([public summary](../explanation/research-basis.md))
- **Informed:** all contributors

## Context and problem statement

The data pipeline needs an ASR to clean Tajik training data, and the
eval suite needs an ASR to report CER. The default choice in many
pipelines — Whisper — is not usable for Tajik: the published FLEURS
WER for Whisper large-v2 on Tajik is
[85.8%](https://arxiv.org/abs/2212.04356) (Whisper paper, FLEURS
results). At that error rate Whisper can neither judge Tajik output nor
clean Tajik data. Two Tajik ASRs exist with permissive licenses:
[alphacep/vosk-model-tajik](https://huggingface.co/alphacep/vosk-model-tajik)
and
[Peacockery/omni-ctc-300m-tajik](https://huggingface.co/Peacockery/omni-ctc-300m-tajik)
(both Apache-2.0). Their published FLEURS Tajik WERs — 12.43% (Vosk)
and 17.17% (omni-ctc), reported by the model authors on their cards —
are far below Whisper's but still high: the metric floor is noisy, and
on conversational speech the same class of models scores 26–62% WER
([survey](https://raw.githubusercontent.com/alphacep/awesome-speech/main/tajik.md)).
Both were trained on
[Peacockery/tajik-asr-corpus-v3](https://huggingface.co/datasets/Peacockery/tajik-asr-corpus-v3),
which contains FLEURS `tg_tj` material — so FLEURS-based numbers from
either model carry a contamination risk. The same corpus is also the
largest known Tajik speech set (1,071 h), but its underlying audio is
YouTube-derived and its CC-BY-4.0 license covers the labels only.

## Decision drivers

- Tajik intelligibility must be judged by an ASR that actually knows
  Tajik.
- No circularity: the ASR that cleans data or shapes rewards must not
  be the ASR that reports the release CER.
- Every reported CER needs its floor: the same ASR's error rate on
  ground-truth recordings of the same texts.
- Contamination must be checked before any FLEURS number is trusted.
- Released weights may only be trained on data whose audio provenance
  is legally clear.
- Native-rater MOS remains the release gate regardless of automatic
  metrics.

## Considered options

1. Whisper for cleaning and evaluation (the pipeline default).
2. Tajik ASRs for both roles, with role separation, CER floors, and
   contamination checks.
3. Human evaluation only, no automatic CER.

## Decision outcome

Chosen option: **Tajik ASRs with separated roles**.

- **Whisper is not used to judge Tajik or to clean Tajik data.** The
  published FLEURS WER of
  [85.8% for large-v2](https://arxiv.org/abs/2212.04356) disqualifies it
  for both roles.
- **Cleaning and rewards** use the Tajik ASRs
  ([vosk-model-tajik](https://huggingface.co/alphacep/vosk-model-tajik),
  [omni-ctc-300m-tajik](https://huggingface.co/Peacockery/omni-ctc-300m-tajik),
  both Apache-2.0).
- **The ASR used for cleaning/rewards is never the ASR used for the
  reported CER.** With two Tajik ASRs available, one cleans and the
  other reports; the assignment is fixed per release and recorded in
  the model card.
- **Always publish the ground-truth CER floor beside our CER**: the
  evaluation ASR transcribes the reference recordings of the same
  texts, and that error rate ships next to the synthesized-audio CER
  ([evaluation reference](../reference/evaluation.md)).
- **Contamination check before FLEURS numbers are trusted.** Both
  Tajik ASRs were trained on
  [tajik-asr-corpus-v3](https://huggingface.co/datasets/Peacockery/tajik-asr-corpus-v3),
  which includes FLEURS `tg_tj`. FLEURS results are reported only with
  an explicit contamination check; the independent golden test set
  remains the primary evaluation.
- **Native-rater MOS remains the release gate.**

Data decisions that follow from the same review:

- **FLEURS `tg_tj` is evaluation only** — never training data for
  released weights.
- **[tajik-asr-corpus-v3](https://huggingface.co/datasets/Peacockery/tajik-asr-corpus-v3)
  (1,071 h) is blocked for released weights** until a legal review of
  the underlying YouTube audio. The CC-BY-4.0 license covers the labels
  only; the audio rights are unresolved
  ([data sources](../data/sources.md)).
- **Persian transfer uses ManaTTS (CC0)**
  ([MahtaFetrat/Mana-TTS](https://huggingface.co/datasets/MahtaFetrat/Mana-TTS)).
- **Common Voice availability must be re-verified at Mozilla Data
  Collective** before any Common Voice data is used.

### Consequences

- Good: CER becomes meaningful for Tajik, with a published floor that
  separates model errors from ASR errors.
- Good: cleaning and evaluation stay independent; FLEURS contamination
  is surfaced instead of silently inflating results.
- Bad: the largest known Tajik corpus (1,071 h) is unusable for
  released weights until legal review clears the audio; Phase 1
  training relies on the pilot set and cleared sources.
- Bad: two ASRs to maintain and calibrate; role assignment must be
  tracked per release.
- Bad: FLEURS numbers need a contamination check every time they are
  reported.

### Confirmation

Model cards record the cleaning ASR, the evaluation ASR, the
ground-truth CER floor, and the contamination-check outcome for any
FLEURS number. The release checklist verifies the roles differ and the
floor is present. Data sources carry the blocked status until legal
review is recorded.

## Pros and cons of the options

### Whisper for both roles

- Good: one well-known model; strong tooling.
- Bad: [85.8% FLEURS WER on Tajik (large-v2)](https://arxiv.org/abs/2212.04356)
  makes its judgments noise for this language; cleaning would discard
  good audio and keep bad audio.

### Tajik ASRs with separated roles

- Good: language-appropriate judgments; no circularity; honest floors;
  contamination surfaced.
- Bad: both models share a training corpus (contamination risk to
  manage); smaller ecosystems than Whisper.

### Human evaluation only

- Good: no ASR bias at all.
- Bad: too slow and expensive for iteration and CI; automatic CER with
  a floor is a useful regression signal alongside the human gate.

## More information

- [Evaluation reference](../reference/evaluation.md) — metrics, floors,
  gates.
- [Data strategy](../explanation/data-strategy.md) and
  [data sources](../data/sources.md).
- [ADR 0010](0010-adapt-permissive-bases.md) — the pilot these metrics
  judge.
- [Whisper paper](https://arxiv.org/abs/2212.04356) — source of the
  FLEURS Tajik WER.
- [Research basis](../explanation/research-basis.md) — public summary
  of the SOTA review behind this decision.
- Revisit if a materially better Tajik ASR appears, or if legal review
  clears the corpus audio.
