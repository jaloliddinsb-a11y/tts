---
title: multivoice-flow-tg
language:
  - tg
pipeline_tag: text-to-speech
library_name: multivoice-models
license: other
license_name: multivoice-model-license
license_link: https://github.com/jaloliddinsb-a11y/tts/blob/main/MODEL_LICENSE.md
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
- **Type**: non-autoregressive conditional flow-matching (rectified
  flow) Diffusion Transformer over 24 kHz log-mel (100 bins), with a
  ConvNeXt-V2 text encoder, explicit duration predictor, in-context
  speaker prompt (5–15 s) plus global speaker embedding, and a shared
  Vocos-style iSTFT vocoder. Few-step inference via distillation
  (target 4–8 NFE). Architecture explanation:
  [models](../explanation/models.md).
- **Version / date**: to be reported at release (tag `model-vX.Y.Z`).
- **License**: code Apache-2.0; weights
  [MultiVoice Model License](https://github.com/jaloliddinsb-a11y/tts/blob/main/MODEL_LICENSE.md) (draft until
  finalized) with use-based restrictions.
- **Contact**: via the repository (issues/discussions); see
  [MAINTAINERS.md](https://github.com/jaloliddinsb-a11y/tts/blob/main/MAINTAINERS.md).
- **Watermark**: every output watermarked with AudioSeal; detector
  published.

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
| CER (independent ASR, golden set, overall) | to be reported at release |
| CER per category (numbers, dates, money, loanwords, izofa, names) | to be reported at release |
| SECS (cloning vs reference) | to be reported at release |
| UTMOS / DNSMOS (informative) | to be reported at release |
| Human MOS (native Tajik raters, with CI and rater count) | to be reported at release |
| Human SMOS (cloning) | to be reported at release |
| RTF (with hardware, NFE, batch) | to be reported at release |
| First-packet latency p50/p95 (warm/cold) | to be reported at release |
| 48 kHz render quality (ViSQOL, mono-compatibility) | to be reported at release |

Decision thresholds (initial targets): CER ≤ 10%, MOS ≥ 3.8/5,
SMOS ≥ 3.5/5, watermark detectable on all sampled outputs.

## Evaluation data

The Tajik golden test set (~1–2 h, estimate): numbers, dates, money,
loanwords, izofa, names, long sentences; independent of training data;
consenting annotators; published as
`multivoice/multivoice-golden-testset-tg` with a datasheet.

## Training data

To be reported at release: every source listed in
[data sources](../data/sources.md) with verified license and hours, a
[datasheet](../data/datasheet-template.md) per dataset, and signed
release forms for recorded voices. Transfer languages: Persian,
Russian. No NC/ND-licensed data; no unverified checkpoints
([provenance table](../legal/third-party-models.md)).

## Quantitative analyses

To be reported at release: per-category error breakdowns, bias probes
across voices and text domains, and failure examples with audio.

## Ethical considerations

- Voice cloning requires the consent lifecycle (liveness phrase,
  speaker match, moderation, revocation within 30 days); see
  [voice cloning and consent](../explanation/voice-cloning-and-consent.md).
- The watermark is auxiliary, not protection; disclosure of synthetic
  speech is required by the license.
- Low-resource-language models can mispronounce names and numbers
  fluently; critical content needs human review.

## Caveats and recommendations

- Quality statements are targets until this card carries measurements.
- Report misuse via [RESPONSIBLE_AI.md](https://github.com/jaloliddinsb-a11y/tts/blob/main/RESPONSIBLE_AI.md);
  security issues via [SECURITY.md](https://github.com/jaloliddinsb-a11y/tts/blob/main/SECURITY.md).
- Cite via [CITATION.cff](https://github.com/jaloliddinsb-a11y/tts/blob/main/CITATION.cff).
