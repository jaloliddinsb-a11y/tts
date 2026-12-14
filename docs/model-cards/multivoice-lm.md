---
title: multivoice-lm-tg
language:
  - tg
pipeline_tag: text-to-speech
library_name: multivoice-models
license: other
license_name: multivoice-model-license
license_link: https://github.com/jaloliddinsb-a11y/tts/blob/main/MODEL_LICENSE.md
base_model: Qwen/Qwen2.5-0.5B
tags:
  - text-to-speech
  - tajik
  - speech-lm
  - voice-cloning
  - multivoice
---

# multivoice-lm model card

!!! note "Status: not yet trained"

    This card is the release template for `multivoice-lm` (Phase 2).
    No weights exist. Every metric field reads "to be reported at
    release". The `base_model` metadata reflects the planned
    initialization (Qwen2.5-0.5B); it is corrected at release if the
    actual initialization differs. Structure follows Mitchell et al.
    (2019).

## Model details

- **Name**: `multivoice-lm` (Tajik), Hub repo
  `multivoice/multivoice-lm-tg` (org name pending owner confirmation).
- **Developed by**: The MultiVoice Authors.
- **Type**: CosyVoice-style pipeline — a 0.5B decoder-only text-speech
  LM (planned initialization from Qwen2.5-0.5B, Apache-2.0) predicting
  single-codebook semantic speech tokens at 25 Hz, then a
  flow-matching token-to-mel decoder, then the shared Vocos-style
  vocoder. Bistreaming; zero-shot cloning from 3–15 s. Architecture
  explanation: [models](../explanation/models.md).
- **Version / date**: to be reported at release (tag `model-vX.Y.Z`).
- **License**: code Apache-2.0; weights
  [MultiVoice Model License](https://github.com/jaloliddinsb-a11y/tts/blob/main/MODEL_LICENSE.md) (draft until
  finalized) with use-based restrictions.
- **Contact**: via the repository; see
  [MAINTAINERS.md](https://github.com/jaloliddinsb-a11y/tts/blob/main/MAINTAINERS.md).
- **Watermark**: every output watermarked with AudioSeal; detector
  published.
- **Initialization gate**: any third-party checkpoint used for
  initialization must clear the licensing gate first
  ([provenance table](../legal/third-party-models.md)); the fallback
  is training the LM from Qwen2.5-0.5B on our own speech tokens.

## Intended use

- Premium Tajik TTS ("HD voice"): expressive narration, dubbing,
  audiobooks, and high-similarity consent-verified cloning.
- Primary users: professional content creators and businesses with
  consented voices.

### Out-of-scope use

Same prohibitions as `multivoice-flow` (impersonation without consent,
fraud, disinformation, harassment, watermark removal), plus: not
intended for latency-critical interactive use where
`multivoice-flow` is the better fit. See
[RESPONSIBLE_AI.md](https://github.com/jaloliddinsb-a11y/tts/blob/main/RESPONSIBLE_AI.md).

## Factors

- **Voices and dialects**: preset and cloned voices reflect their
  reference speakers; coverage listed per release.
- **Reference quality**: cloning similarity depends on reference
  audio; noisy or short references degrade quality and can leak
  reference artifacts.
- **Language**: Tajik (`tg`) first.
- **Expressiveness**: the family's purpose; evaluated with CMOS
  against `multivoice-flow`.

## Metrics

To be reported at release, per the
[evaluation reference](../reference/evaluation.md):

| Metric | Value |
|---|---|
| CER (independent ASR, golden set, overall and per category) | to be reported at release |
| SECS (cloning vs reference) | to be reported at release |
| UTMOS / DNSMOS (informative) | to be reported at release |
| Human MOS (native Tajik raters, with CI and rater count) | to be reported at release |
| Human SMOS (cloning) | to be reported at release |
| CMOS vs multivoice-flow (expressiveness tasks) | to be reported at release |
| RTF and first-packet latency (with hardware, batching) | to be reported at release |
| 48 kHz render quality (ViSQOL, mono-compatibility) | to be reported at release |

Decision thresholds (initial targets): CER ≤ 10%, MOS ≥ 3.8/5,
SMOS ≥ 3.5/5, CMOS preference over flow on expressiveness tasks,
watermark detectable on all sampled outputs.

## Evaluation data

The Tajik golden test set (`multivoice/multivoice-golden-testset-tg`),
shared with `multivoice-flow` and independent of training data;
expressiveness tasks add paired comparison items at release.

## Training data

To be reported at release: verified sources
([data sources](../data/sources.md)), datasheets, signed release
forms. Speech tokens are derived from consented recordings; the LM
initialization checkpoint's provenance is recorded in the
[provenance table](../legal/third-party-models.md) before use.

## Quantitative analyses

To be reported at release: per-category errors, cloning similarity
distributions versus reference length/quality, and failure examples.

## Ethical considerations

- Higher cloning fidelity raises the abuse stakes: the consent
  lifecycle, public-figure blocklist, moderation, and revocation apply
  unchanged ([explanation](../explanation/voice-cloning-and-consent.md)).
- The Hub repo is **gated**: access requires accepting the consent
  policy and the model license.
- Expressive synthetic speech is more persuasive; the disclosure duty
  in the license matters more, not less.

## Caveats and recommendations

- Quality statements are targets until measured.
- Prefer `multivoice-flow` for interactive, latency-sensitive use.
- Report misuse via [RESPONSIBLE_AI.md](https://github.com/jaloliddinsb-a11y/tts/blob/main/RESPONSIBLE_AI.md);
  security issues via [SECURITY.md](https://github.com/jaloliddinsb-a11y/tts/blob/main/SECURITY.md).
- Cite via [CITATION.cff](https://github.com/jaloliddinsb-a11y/tts/blob/main/CITATION.cff).
