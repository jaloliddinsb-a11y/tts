---
title: Research basis
description: Public summary of the December 2026 state-of-the-art TTS review behind ADRs 0010-0014, with primary sources, unverified claims, and open questions.
---

# Research basis

In December 2026 a state-of-the-art review of text-to-speech was
prepared for this project: model families, licensing, low-resource adaptation,
streaming, watermarking, cloning safety, and evaluation. ADRs
[0010](../adr/0010-adapt-permissive-bases.md)–[0014](../adr/0014-licensing-gate.md)
cite it as the "SOTA research review". This page is its public summary.
**Every number below was published by others** — papers, model cards,
or license files, linked at each claim. None is a MultiVoice
measurement; our own numbers arrive with the pilot.

## Key findings

### Adaptation beats from-scratch training at our scale

- An [Irish adaptation of Qwen3-TTS](https://arxiv.org/abs/2610.38384)
  used **12.8 h** of Common Voice Irish: CER **0.437** zero-shot →
  **0.225** fine-tuned → **0.159** after one round of rejection
  fine-tuning with a Wiktionary-derived pronunciation critic — beating
  a tuned from-scratch system (0.397).
- A community [Albanian recipe for CosyVoice 3](https://huggingface.co/nardi/cosyvoice3-albanian-llm)
  added a language absent from the base with **55 h** and LoRA (r=32)
  on the LLM only, flow decoder and vocoder frozen. No CER/MOS
  published.
- [OmniVoice](https://arxiv.org/abs/2604.00688) reports Tajik CER
  **2.36%** on FLEURS from just **9.23 h** of Tajik inside a large
  multilingual mix — but its weights are CC-BY-NC, so it is an
  internal research reference only, never a product base.

These precedents size our 10–20 h pilot; none measures Tajik on a
commercially licensed base ([ADR 0010](../adr/0010-adapt-permissive-bases.md)).

### Licensing: read the card body, not the tag

F5-TTS, E2-TTS, ZipVoice, OmniVoice, MaskGCT, Spark-TTS, Llasa/X-Codec2
and MMS-TTS all ship non-commercial weights, largely because they
trained on [Emilia](https://huggingface.co/datasets/amphion/Emilia-Dataset)
(CC-BY-NC). Several look permissive because the *code* is Apache-2.0
or MIT and the HF license tag is absent or misleading — e.g. the
[ZipVoice card body](https://huggingface.co/k2-fsa/ZipVoice/raw/main/README.md).
Others carry conditional terms: the
[Fish Audio Community License](https://raw.githubusercontent.com/fishaudio/fish-speech/main/LICENSE)
grants no license for a hosted TTS service and caps other commercial
use at USD 500,000 revenue; the
[Higgs v2 tokenizer license](https://huggingface.co/bosonai/higgs-audio-v2-tokenizer/raw/main/LICENSE)
requires a separate license above 100,000 annual active users plus
naming and attribution duties. The full deny-list and counsel list,
each with its primary source, live in
[third-party models](../legal/third-party-models.md)
([ADR 0014](../adr/0014-licensing-gate.md)).

### Tajik ASR and data already exist — with caveats

- Whisper cannot judge Tajik: FLEURS WER **85.8%** (large-v2) in the
  [Whisper paper](https://arxiv.org/abs/2212.04356).
- Two permissive Tajik ASRs exist:
  [vosk-model-tajik](https://huggingface.co/alphacep/vosk-model-tajik)
  (FLEURS WER **12.43%**) and
  [omni-ctc-300m-tajik](https://huggingface.co/Peacockery/omni-ctc-300m-tajik)
  (**17.17%**), both Apache-2.0, both author-reported. One cleans
  data, the other reports CER — never the same model
  ([ADR 0011](../adr/0011-tajik-asr-and-evaluation.md)).
- A [1,071 h Tajik corpus](https://huggingface.co/datasets/Peacockery/tajik-asr-corpus-v3)
  exists (CC-BY-4.0), but the labels are machine-generated and the
  license covers the labels, not the underlying YouTube audio; it is
  blocked for released weights pending legal review.

### Graphemes first, IPA as an override

Leading multilingual systems consume text directly:
[OmniVoice](https://arxiv.org/html/2604.00688v3) removed G2P entirely,
and [MMS](https://arxiv.org/html/2305.13516v1) found letter-based
models beat romanization for all FLEURS languages except Amharic and
Korean. Tajik Cyrillic is near-phonemic, so the frontend keeps its
linguistic work while the model reads graphemes
([ADR 0012](../adr/0012-graphemes-first-ipa-override.md)).

### Few-step sampling, vocoders, and 48 kHz

- [ZipVoice](https://arxiv.org/html/2506.13053v3) shows guidance
  distillation reaching **4 NFE with better WER than its 16-NFE
  teacher** (1.64 vs 1.70), while 1–2 NFE text-to-mel collapses without
  explicit durations. We reimplement the method from the
  [Apache-2.0 code](https://github.com/k2-fsa/ZipVoice); the weights
  are deny-listed.
- [Antalia-2 Mini](https://arxiv.org/abs/2611.13811) cut WER
  **3.89% → 1.75%** by fine-tuning the vocoder on the acoustic model's
  own mel spectrograms — the cheapest quality win in the review.
- Native 48 kHz generation now exists in permissive systems
  ([VoxCPM2](https://github.com/OpenBMB/VoxCPM), Apache-2.0), so
  bandwidth extension becomes a fallback, not the default.
- The review's proposed Phase-2 from-scratch flow design (cited in
  older notes as "research item R14"): a **tokenizer-free flow DiT
  over the continuous latents of a frozen 16 kHz-in/48 kHz-out audio
  VAE, with character input**, as published in
  [FreyaTTS](https://arxiv.org/abs/2607.09530) (183M, Apache-2.0).
  Research only, not a release commitment.

### Watermarking and consent: attribution aids, not protection

- A published training-free attack removes AudioSeal's detection flag
  at PESQ ≥ 3.6 ([arXiv 2608.16566](https://arxiv.org/abs/2608.16566)),
  and no surveyed watermark survives DAC re-synthesis
  ([RAW-Bench](https://arxiv.org/html/2505.19663v2)). AudioSeal's own
  authors conclude detector weights should stay private
  ([paper §6](https://arxiv.org/html/2401.17264v1)) — hence the
  private detector and hosted verification API
  ([ADR 0013](../adr/0013-private-watermark-detector.md)).
- EU AI Act [Art. 50(2)](https://artificialintelligenceact.eu/article/50/)
  requires machine-readable marking of synthetic audio from
  2 August 2026, qualified by "as far as this is technically
  feasible" — the limitations must be documented, not hidden.
- Speaker verification alone accepts most clones: attack success
  **≥97.5%** against standalone SV
  ([SMIA](https://arxiv.org/abs/2509.07677)); detectors accepted
  **67.4–99.4%** of clones from an unseen generator
  ([arXiv 2612.14852](https://arxiv.org/abs/2612.14852)). Consent
  therefore needs nonce challenges, live capture, anti-spoofing, and
  human review ([voice cloning and consent](voice-cloning-and-consent.md)).

### Evaluation: humans gate, machines inform

Learned MOS predictors are unreliable judges: a pre-registered
five-predictor panel agreed with human rankings on **1 of 13**
same-voice comparisons ([Spero-1](https://arxiv.org/html/2612.08475v1)).
Every reported CER ships with the evaluation ASR's ground-truth floor,
and native-rater MOS stays the release gate
([evaluation](../reference/evaluation.md)).

## Unverified / vendor-reported

Claims the review could not confirm from primary sources, or that
come from vendors' own tables without independent reproduction:

- **Vendor-reported numbers**: CosyVoice 3 / GLM-TTS RL gains and
  speaker-similarity tables, dots.tts and Fish-Speech latency figures
  come from the authors' READMEs, not independent runs.
- **Unverified licenses**: the WavLM-SV fine-tune checkpoint and
  VoxCeleb/CNCeleb commercial training terms; latent-domain watermark
  schemes (WMCodec, VoiceMark, AlignMark, AWARE); several 2026 systems
  (Luna-TTS, StepAudio 3, ZONOS3 and others).
- **Single-paper results, pending replication**: the AudioSeal-removal
  attack ([2608.16566](https://arxiv.org/abs/2608.16566)) is
  single-author; treat as indicative.
- **Unresolved provenance**: the 1,071 h corpus's YouTube audio rights;
  Common Voice per-dataset terms (it left Hugging Face in October 2025
  and moved to [Mozilla Data Collective](https://datacollective.mozillafoundation.org));
  NeuCodec lists Emilia among its training sets despite an Apache-2.0
  grant.
- **No published Tajik number exists for any permissive base**, and
  the Albanian recipe publishes no CER. Tajik transfer quality is
  unproven until our pilot measures it.

## Open questions the pilot must answer

1. Does a commercially licensed base (CosyVoice 3, Qwen3-TTS,
   LongCat) transfer to Tajik at all, and which transfers best on the
   same 10–20 h set?
2. Is Persian transfer worth its cost, given ASR evidence that
   related-language pre-adaptation adds little once ≥1 h of target
   data exists ([arXiv 2607.04814](https://arxiv.org/abs/2607.04814))?
3. Is the machine-labelled 1,071 h corpus usable after native
   spot-checks and legal review?
4. Native 48 kHz vs 24 kHz + bandwidth extension: a paired listening
   test decides the paid-tier claim.
5. Does the watermark survive our own render chain (MP3/Opus export,
   loudness, spatial rendering)?
6. What is our own consent flow's attack-acceptance rate, with and
   without anti-spoofing fusion?
7. Does the vocoder-on-own-mels gain (3.89% → 1.75% published for
   Turkish) transfer to Tajik?

## Where the findings land

- [ADR 0010](../adr/0010-adapt-permissive-bases.md) — adaptation
  pilot, distillation, vocoder fine-tuning, post-training order.
- [ADR 0011](../adr/0011-tajik-asr-and-evaluation.md) — Tajik ASR
  roles, floors, contamination, data blocks.
- [ADR 0012](../adr/0012-graphemes-first-ipa-override.md) —
  graphemes first.
- [ADR 0013](../adr/0013-private-watermark-detector.md) — private
  detector, hosted verification.
- [ADR 0014](../adr/0014-licensing-gate.md) and
  [third-party models](../legal/third-party-models.md) — the
  licensing gate, deny-list, counsel list.
