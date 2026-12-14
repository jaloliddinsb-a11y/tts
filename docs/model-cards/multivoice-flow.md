---
title: multivoice-flow-tg
language:
  - tg
pipeline_tag: text-to-speech
library_name: multivoice-models
license: other
license_name: multivoice-model-license
license_link: https://github.com/jaloliddinsb-a11y/tts/blob/main/MODEL_LICENSE.md
base_model: meituan-longcat/LongCat-AudioDiT-1B
tags:
  - text-to-speech
  - tajik
  - flow-matching
  - streaming
  - multivoice
---

# multivoice-flow model card

!!! note "Status: not yet trained"

    This card is the release template for `multivoice-flow` (Phase 1).
    No weights exist. Every metric field reads "to be reported at
    release"; the card is completed with measured values in the same
    PR as the release tag. Structure follows Mitchell et al. (2019).

## Model details

- **Name**: `multivoice-flow` (Tajik), Hub repo
  `multivoice/multivoice-flow-tg` (org name pending owner confirmation).
- **Developed by**: The MultiVoice Authors.
- **Type**: non-autoregressive conditional flow-matching Diffusion
  Transformer, **adapted in the Phase 1 pilot from
  [meituan-longcat/LongCat-AudioDiT-1B](https://huggingface.co/meituan-longcat/LongCat-AudioDiT-1B)
  (MIT)** — not trained from scratch. Input: normalized Tajik Cyrillic
  graphemes/BPE with stress and phrase-break marks (IPA is an optional
  pronunciation override). In-context speaker prompt (5–15 s) plus
  global speaker embedding; shared vocoder, additionally fine-tuned on
  mels from our own acoustic model. Few-step inference via guidance
  distillation in the ZipVoice style (target 4–8 NFE; method
  reimplemented, ZipVoice weights never used). The detailed
  architecture follows the adapted base and is recorded at release.
  Architecture explanation: [models](../explanation/models.md).
- **Tajik transfer**: the base does not support Tajik; transfer quality
  is measured in the pilot and reported below, not assumed.
- **Version / date**: to be reported at release (tag `model-vX.Y.Z`).
- **License**: code Apache-2.0; weights
  [MultiVoice Model License](https://github.com/jaloliddinsb-a11y/tts/blob/main/MODEL_LICENSE.md) (draft until
  finalized) with use-based restrictions.
- **Contact**: via the repository (issues/discussions); see
  [MAINTAINERS.md](https://github.com/jaloliddinsb-a11y/tts/blob/main/MAINTAINERS.md).
- **Watermark**: every output watermarked with AudioSeal. The
  production detector weights are **not published**; verification goes
  through a rate-limited hosted API and a signed manifest/fingerprint
  registry ([ADR 0013](../adr/0013-private-watermark-detector.md)).

## Intended use

- Tajik text-to-speech for accessibility, education, content creation,
  and research, with preset voices or consent-verified cloned voices.
- Streaming applications (chunked sentence synthesis).
- Primary users: Tajik-speaking communities, developers, researchers.

### Out-of-scope use

Prohibited by the model license: impersonation or cloning without
documented consent, fraud, disinformation presented as real speech,
harassment, watermark removal. Out of scope: safety-critical
announcements without human review. See
[RESPONSIBLE_AI.md](https://github.com/jaloliddinsb-a11y/tts/blob/main/RESPONSIBLE_AI.md).

## Factors

- **Voices**: preset voices reflect the recorded speakers' accent,
  gender, and style; dialect coverage of Tajik is limited and listed
  per release.
- **Domains**: read speech; expressive/spontaneous styles are the
  `multivoice-lm` family's goal.
- **Language**: Tajik (`tg`) first; other languages require their own
  packs, data, and eval gates.
- **Text phenomena**: numbers, dates, money, loanwords, izofa, and
  names are the known risk areas; per-category results below.

## Metrics

To be reported at release, per the
[evaluation reference](../reference/evaluation.md):

| Metric | Value |
|---|---|
| CER (independent Tajik ASR, golden set, overall) | to be reported at release |
| Ground-truth CER floor (same ASR, reference recordings) | to be reported at release |
| CER per category (numbers, dates, money, loanwords, izofa, names) | to be reported at release |
| SECS (cloning vs reference) | to be reported at release |
| UTMOS / DNSMOS (informative) | to be reported at release |
| Human MOS (native Tajik raters, with CI and rater count) | to be reported at release |
| Human SMOS (cloning) | to be reported at release |
| RTF (with hardware, NFE, batch) | to be reported at release |
| First-packet latency p50/p95 (warm/cold) | to be reported at release |
| 48 kHz render quality (ViSQOL, paired listening test, mono-compatibility) | to be reported at release |

Decision thresholds (initial targets): CER ≤ 10%, MOS ≥ 3.8/5,
SMOS ≥ 3.5/5, watermark detectable on all sampled outputs.

## Evaluation data

The Tajik golden test set (~1–2 h, estimate): numbers, dates, money,
loanwords, izofa, names, long sentences; independent of training data;
consenting annotators; published as
`multivoice/multivoice-golden-testset-tg` with a datasheet. FLEURS
`tg_tj` is evaluation only; any FLEURS number ships with a
contamination check (both Tajik ASRs trained on a corpus containing
FLEURS material). The cleaning ASR and the evaluation ASR are named
here at release and never coincide.

## Training data

To be reported at release: every source listed in
[data sources](../data/sources.md) with verified license and hours, a
[datasheet](../data/datasheet-template.md) per dataset, and signed
release forms for recorded voices. Phase 1 adaptation uses the 10–20 h
Tajik pilot set; Persian transfer uses ManaTTS (CC0). FLEURS `tg_tj` is
evaluation only; [tajik-asr-corpus-v3](https://huggingface.co/datasets/Peacockery/tajik-asr-corpus-v3)
is blocked for released weights pending legal review of its YouTube
audio. No NC/ND-licensed data; no unverified checkpoints; the base
model's gate record is complete before use
([provenance table](../legal/third-party-models.md)).

## Quantitative analyses

To be reported at release: per-category error breakdowns, bias probes
across voices and text domains, and failure examples with audio.

## Ethical considerations

- Voice cloning requires the consent lifecycle (live capture with a
  random spoken nonce, anti-spoofing and replay detection, speaker
  match, abstain-to-human-review, moderation, revocation within 30
  days); see
  [voice cloning and consent](../explanation/voice-cloning-and-consent.md).
- The watermark is an attribution aid, not protection: AudioSeal is
  public and MIT-licensed, and a motivated attacker can remove it.
  Disclosure of synthetic speech is required by the license.
- Low-resource-language models can mispronounce names and numbers
  fluently; critical content needs human review.

## Caveats and recommendations

- Quality statements are targets until this card carries measurements.
- Report misuse via [RESPONSIBLE_AI.md](https://github.com/jaloliddinsb-a11y/tts/blob/main/RESPONSIBLE_AI.md);
  security issues via [SECURITY.md](https://github.com/jaloliddinsb-a11y/tts/blob/main/SECURITY.md).
- Cite via [CITATION.cff](https://github.com/jaloliddinsb-a11y/tts/blob/main/CITATION.cff).
