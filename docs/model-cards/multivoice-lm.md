---
title: multivoice-lm-tg
language:
  - tg
pipeline_tag: text-to-speech
library_name: multivoice-models
license: other
license_name: multivoice-model-license
license_link: https://github.com/jaloliddinsb-a11y/tts/blob/main/MODEL_LICENSE.md
base_model:
  - FunAudioLLM/Fun-CosyVoice3-0.5B-2512
  - Qwen/Qwen3-TTS-12Hz-0.6B-Base
tags:
  - text-to-speech
  - tajik
  - speech-lm
  - voice-cloning
  - multivoice
---

# multivoice-lm model card

!!! note "Status: not yet trained"

    This card is the release template for `multivoice-lm` (Phase 2
    release; adaptation in the Phase 1 pilot). No weights exist. Every
    metric field reads "to be reported at release". The `base_model`
    metadata lists the two pilot candidates; it is corrected at
    release to the single winner picked by measurement. Structure
    follows Mitchell et al. (2019).

## Model details

- **Name**: `multivoice-lm` (Tajik), Hub repo
  `multivoice/multivoice-lm-tg` (org name pending owner confirmation).
- **Developed by**: The MultiVoice Authors.
- **Type**: speech-LM pipeline **adapted in the Phase 1 pilot** from
  one of two permissively licensed bases (winner picked by measurement
  on the same 10–20 h Tajik set):
  [FunAudioLLM/Fun-CosyVoice3-0.5B-2512](https://huggingface.co/FunAudioLLM/Fun-CosyVoice3-0.5B-2512)
  (Apache-2.0, CosyVoice-style LM + flow-matching token-to-mel decoder)
  or
  [Qwen/Qwen3-TTS-12Hz-0.6B-Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base)
  (Apache-2.0, 0.6B LM with a 12 Hz multi-codebook tokenizer). Token
  rate and codebook layout follow the chosen base. Input: normalized
  Tajik Cyrillic graphemes/BPE (IPA is an optional pronunciation
  override). Shared vocoder, additionally fine-tuned on mels from our
  own acoustic model. Bistreaming; zero-shot cloning from 3–15 s
  (design target). Architecture explanation:
  [models](../explanation/models.md).
- **Tajik transfer**: neither base supports Tajik; transfer quality is
  measured in the pilot and reported below, not assumed.
- **Version / date**: to be reported at release (tag `model-vX.Y.Z`).
- **License**: code Apache-2.0; weights
  [MultiVoice Model License](https://github.com/jaloliddinsb-a11y/tts/blob/main/MODEL_LICENSE.md) (draft until
  finalized) with use-based restrictions.
- **Contact**: via the repository; see
  [MAINTAINERS.md](https://github.com/jaloliddinsb-a11y/tts/blob/main/MAINTAINERS.md).
- **Watermark**: every output watermarked with AudioSeal. The
  production detector weights are **not published**; verification goes
  through a rate-limited hosted API and a signed manifest/fingerprint
  registry ([ADR 0013](../adr/0013-private-watermark-detector.md)).
- **Initialization gate**: the base must clear the licensing gate
  before use ([provenance table](../legal/third-party-models.md)).
  There is no from-scratch fallback in Phase 1; if no candidate clears
  the gate and the pilot measurements, the release slips
  ([ADR 0010](../adr/0010-adapt-permissive-bases.md)).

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
| CER (independent Tajik ASR, golden set, overall and per category) | to be reported at release |
| Ground-truth CER floor (same ASR, reference recordings) | to be reported at release |
| SECS (cloning vs reference) | to be reported at release |
| UTMOS / DNSMOS (informative) | to be reported at release |
| Human MOS (native Tajik raters, with CI and rater count) | to be reported at release |
| Human SMOS (cloning) | to be reported at release |
| CMOS vs multivoice-flow (expressiveness tasks) | to be reported at release |
| RTF and first-packet latency (with hardware, batching) | to be reported at release |
| 48 kHz render quality (ViSQOL, paired listening test, mono-compatibility) | to be reported at release |

Decision thresholds (initial targets): CER ≤ 10%, MOS ≥ 3.8/5,
SMOS ≥ 3.5/5, CMOS preference over flow on expressiveness tasks,
watermark detectable on all sampled outputs.

## Evaluation data

The Tajik golden test set (`multivoice/multivoice-golden-testset-tg`),
shared with `multivoice-flow` and independent of training data;
expressiveness tasks add paired comparison items at release. FLEURS
`tg_tj` is evaluation only; any FLEURS number ships with a
contamination check. The cleaning ASR and the evaluation ASR are named
here at release and never coincide.

## Training data

To be reported at release: verified sources
([data sources](../data/sources.md)), datasheets, signed release
forms. Adaptation uses the 10–20 h Tajik pilot set; Persian transfer
uses ManaTTS (CC0); FLEURS `tg_tj` is evaluation only and
[tajik-asr-corpus-v3](https://huggingface.co/datasets/Peacockery/tajik-asr-corpus-v3)
is blocked for released weights pending legal review of its YouTube
audio. Speech tokens are derived from consented recordings; the base
checkpoint's provenance is recorded in the
[provenance table](../legal/third-party-models.md) before use.
Post-training follows LoRA SFT → one RAFT round → optional DPO;
UTMOS/DNSMOS are never rewards or gates.

## Quantitative analyses

To be reported at release: per-category errors, cloning similarity
distributions versus reference length/quality, and failure examples.

## Ethical considerations

- Higher cloning fidelity raises the abuse stakes: the consent
  lifecycle (live capture with a random spoken nonce, anti-spoofing and
  replay detection, speaker match, abstain-to-human-review),
  public-figure blocklist, moderation, and revocation apply unchanged
  ([explanation](../explanation/voice-cloning-and-consent.md)).
- The watermark is an attribution aid, not protection: AudioSeal is
  public and MIT-licensed, and a motivated attacker can remove it.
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
