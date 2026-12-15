---
title: Third-party models
description: Provenance and licensing gate for every third-party checkpoint and component MultiVoice considers or uses.
---

# Third-party models

**Licensing gate** ([ADR 0014](../adr/0014-licensing-gate.md)): no
checkpoint or pretrained component is used — for initialization,
fine-tuning, distillation, or shipping — until **all six fields** are
recorded here from primary sources and reviewed by a maintainer:

1. **Code license.**
2. **Weights license, read from the model-card body** of the exact
   revision used (not from repository tags, code licenses, or
   summaries).
3. **Training-data provenance.**
4. **Usage/revenue thresholds** (user-count or revenue caps).
5. **Hosted-service exclusions** (terms forbidding service use).
6. **Derivative/teacher-use clauses** (fine-tunes, distillation, outputs
   as training targets).

The table below carries fields 1–3 as columns; fields 4–6 are recorded
per row under "Terms and notes". See also
[ADR 0005](../adr/0005-open-model-closed-service.md) and
[CONTRIBUTING.md](https://github.com/jaloliddinsb-a11y/tts/blob/main/CONTRIBUTING.md).

Status values: **verified** (all six fields checked and signed off),
**to verify** (candidate; not usable yet), **rejected** (fails the
allowlist or the deny-list), **internal reference only** (may be run
internally; never in weights, training data, or distillation targets).
Nothing is verified yet (Phase 0). License values below are the best
current knowledge; "to verify" means exactly that — the gate re-checks
every claim at time of use, because licenses change between releases.

## Component table

| Component | Role in MultiVoice | Code license | Weights license (model-card body) | Data provenance | Status | Terms and notes |
|---|---|---|---|---|---|---|
| [FunAudioLLM/Fun-CosyVoice3-0.5B-2512](https://huggingface.co/FunAudioLLM/Fun-CosyVoice3-0.5B-2512) | pilot candidate for `multivoice-lm` | Apache-2.0 | Apache-2.0 | upstream pretraining corpora — to verify | to verify | No Tajik support; record thresholds, hosted-service exclusions, derivative clauses from the card body before use |
| [Qwen/Qwen3-TTS-12Hz-0.6B-Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base) | pilot candidate for `multivoice-lm` | Apache-2.0 | Apache-2.0 | 5M+ h multilingual speech (upstream); review terms | to verify | No Tajik support; 12 Hz tokenizer; record thresholds, exclusions, derivative clauses before use |
| [meituan-longcat/LongCat-AudioDiT-1B](https://huggingface.co/meituan-longcat/LongCat-AudioDiT-1B) | pilot candidate for `multivoice-flow` | MIT | MIT | to verify | to verify | No Tajik support; record thresholds, exclusions, derivative clauses before use |
| [k2-fsa ZipVoice](https://github.com/k2-fsa/ZipVoice) | guidance-distillation method reference (reimplementation only) | Apache-2.0 | **weights deny-listed** (CC-BY-NC per [card body](https://huggingface.co/k2-fsa/ZipVoice/raw/main/README.md)) | Emilia / OpenDialog (upstream) | code only | Reimplement from the Apache-2.0 code and [paper](https://arxiv.org/abs/2506.13053); never use the weights ([ADR 0010](../adr/0010-adapt-permissive-bases.md)) |
| [openbmb/VoxCPM2](https://huggingface.co/openbmb/VoxCPM2) | native 48 kHz generation/vocoding candidate | Apache-2.0 | Apache-2.0 | 2M+ h multilingual speech (upstream); review terms | to verify | 48 kHz output; Tajik not among the listed languages; record thresholds, exclusions, derivative clauses before use |
| Vocos | vocoder reference implementation | MIT | MIT (reference weights) — to verify | reference weights trained on open speech corpora — to verify | to verify | Fine-tuned on Tajik + Persian and additionally on mels from our own acoustic model; reference weights only a starting point |
| [BigVGAN-v2 (44 kHz)](https://huggingface.co/nvidia/bigvgan_v2_44khz_128band_512x) | vocoder alternative; 48 kHz path candidate | MIT | MIT — to verify | to verify | to verify | 44 kHz checkpoint resampled to 48 kHz; paired listening test decides versus BWE |
| [AudioSeal](https://huggingface.co/facebook/audioseal) | watermark on every output | MIT | MIT (public); **production detector weights not published** | to verify | to verify | Verification through a rate-limited hosted API + signed manifest/fingerprint registry ([ADR 0013](../adr/0013-private-watermark-detector.md)); attribution aid, not protection |
| WavLM (WavLM-TDNN) | speaker similarity evaluation | MIT | MIT — to verify | to verify | to verify | Evaluation only; not shipped in weights. The **WavLM-SV checkpoint needs counsel** (below) |
| ECAPA-TDNN / SpeechBrain | speaker encoder (cloning, eval, consent) | Apache-2.0 | per checkpoint — to verify | commonly VoxCeleb-derived; terms need review | to verify | VoxCeleb-derived checkpoints may carry research-only terms; verify before any commercial use |
| [alphacep/vosk-model-tajik](https://huggingface.co/alphacep/vosk-model-tajik) | Tajik ASR — cleaning or evaluation role | Apache-2.0 | Apache-2.0 | trained on [tajik-asr-corpus-v3](https://huggingface.co/datasets/Peacockery/tajik-asr-corpus-v3) (includes FLEURS `tg_tj`) | to verify | One of the two Tajik ASRs; the cleaning ASR is never the reported-CER ASR; contamination check before FLEURS numbers ([ADR 0011](../adr/0011-tajik-asr-and-evaluation.md)) |
| [Peacockery/omni-ctc-300m-tajik](https://huggingface.co/Peacockery/omni-ctc-300m-tajik) | Tajik ASR — the other role | Apache-2.0 | Apache-2.0 | fine-tune of facebook/omniASR-CTC-300M on [tajik-asr-corpus-v3](https://huggingface.co/datasets/Peacockery/tajik-asr-corpus-v3) (includes FLEURS `tg_tj`) | to verify | Same role-separation and contamination rules as the Vosk model |
| Whisper | **not used for Tajik** (cleaning or evaluation) | MIT | MIT | weakly supervised web-scale audio (upstream) | rejected for Tajik | Published FLEURS Tajik WER [85.8% (large-v2)](https://arxiv.org/abs/2212.04356) disqualifies it for judging or cleaning Tajik |
| MMS CTC aligner | forced alignment for data cleaning (supports Tajik) | MIT (fairseq-based code) | CC-BY-NC-4.0 | religious-readings recordings; per-language terms | to verify | NC weights: internal data-preparation tool only; never shipped, never distilled into released weights; legal review of alignment-use clearance required before use. The `multivoice-data` alignment adapter is model-agnostic and ships no weights; permissive Tajik alignment weights are to be evaluated. **MMS-TTS weights are deny-listed** (below) |
| [Silero VAD](https://github.com/snakers4/silero-vad) | optional VAD adapter in `multivoice-data` (`vad` extra) | MIT | MIT (model file distributed in the repo) — to verify | to verify | to verify | Caller-supplied ONNX file; nothing bundled or downloaded. Re-read the license at the pinned revision before use; the numpy energy VAD is the default and needs no model |
| OmniVoice (k2-fsa) | **internal quality reference only** | Apache-2.0 | CC-BY-NC | to verify | internal reference only | May be run to compare quality internally; never in weights, training data, or distillation targets ([ADR 0014](../adr/0014-licensing-gate.md)) |
| F5-TTS (original checkpoints) | excluded | MIT (code) | CC-BY-NC | n/a | rejected | Original weights are NonCommercial; never used for commercial models. The architecture may be reimplemented under its code license |

## Deny-list (never in anything shipped)

These artifacts never enter released weights, their training data, or
distillation targets ([ADR 0014](../adr/0014-licensing-gate.md)).
License details are re-read from the model-card body at review time;
the exclusion stands regardless.

| Artifact | Reason (primary source) |
|---|---|
| F5-TTS | [CC-BY-NC-4.0 weights](https://huggingface.co/SWivid/F5-TTS); trained on Emilia (CC-BY-NC) |
| E2-TTS | [CC-BY-NC-4.0 weights](https://huggingface.co/SWivid/E2-TTS); trained on Emilia |
| ZipVoice weights | CC-BY-NC weights stated in the [card body](https://huggingface.co/k2-fsa/ZipVoice/raw/main/README.md), not in the HF license tag; trained on Emilia. The [Apache-2.0 code](https://github.com/k2-fsa/ZipVoice) may be reimplemented |
| OmniVoice weights | CC-BY-NC per the [card body](https://huggingface.co/k2-fsa/OmniVoice/raw/main/README.md); also bundles the Higgs v2 tokenizer under its own license. Internal quality reference only |
| MaskGCT | [CC-BY-NC-4.0 weights](https://huggingface.co/amphion/MaskGCT); trained on Emilia |
| Spark-TTS | [CC-BY-NC-SA-4.0 weights](https://huggingface.co/SparkAudio/Spark-TTS-0.5B); trained on Emilia |
| Llasa / X-Codec2 | CC-BY-NC-4.0 weights ([Llasa-3B](https://huggingface.co/HKUSTAudio/Llasa-3B), [X-Codec2](https://huggingface.co/HKUSTAudio/xcodec2)); Emilia-derived |
| MMS-TTS | [CC-BY-NC-4.0 weights](https://huggingface.co/facebook/mms-tts-tgk) for all languages despite MIT fairseq code (the CTC aligner is a separate, internal-only artifact) |
| XTTS-v2 | [Coqui Public Model License](https://huggingface.co/coqui/XTTS-v2) — non-commercial |
| Higgs Audio v3 | Boson Higgs Audio v3 Research and Non-Commercial License ([repo](https://github.com/boson-ai/higgs-audio)); production, hosted, or revenue use needs a separate commercial license |
| Fish-Speech / OpenAudio | [Fish Audio Community License v1.0](https://raw.githubusercontent.com/fishaudio/fish-speech/main/LICENSE): no license at all for a hosted service whose primary purpose is TTS/voiceover/voice cloning — MultiVoice Cloud is excluded regardless of revenue; other commercial use is capped at USD 500,000 annual revenue; using it to train/distill/improve other speech models is forbidden |
| VibeVoice | MIT tag, but the [README](https://github.com/microsoft/VibeVoice) limits use to research and development, and the TTS code was removed from the repo (2025-09-05) |
| MLAAD | [CC-BY-NC-4.0](https://huggingface.co/datasets/mueller91/MLAAD) — "Commercial use is not permitted"; the production deepfake detector trains on [CodecFake+ (MIT)](https://huggingface.co/datasets/CodecFake/CodecFake_Plus_Dataset) instead |

## Counsel needed before any use

| Artifact | Question for counsel (primary source) |
|---|---|
| IndexTTS-2 / 2.5 | [bilibili Model Use License](https://huggingface.co/IndexTeam/IndexTTS-2/raw/main/LICENSE.txt): a separate license is required above 100M MAU or RMB 1B revenue; §3.4(c) reportedly bars using the model or derivatives to improve any AI model except itself or non-commercial models — needs professional interpretation before any teacher/distillation use |
| Higgs v2 tokenizer | [Boson Higgs Audio 2 Community License](https://huggingface.co/bosonai/higgs-audio-v2-tokenizer/raw/main/LICENSE): commercial use allowed, but >100,000 annual active users requires a separate license from Boson AI; "Built with Higgs Materials…" attribution must be displayed; derived AI models must begin their name with "Higgs Audio 2" — do these duties fit our stack and naming? |
| WavLM-SV checkpoint | checkpoint terms for speaker verification in a commercial service — **unverified**: the WavLM code is MIT, but the SV fine-tune checkpoint license and VoxCeleb/CNCeleb commercial training terms are unconfirmed |
| NeuCodec | [card](https://huggingface.co/neuphonic/neucodec) grants Apache-2.0 but lists Emilia (CC-BY-NC) among its training sets — provenance question for downstream commercial use |

No use until a legal opinion is recorded in the row or linked from it.

## Rules

1. **Record before use.** A PR that introduces a component adds or
   updates its row with all six fields filled from primary sources
   (license files, model-card bodies, papers) — not from memory or
   summaries.
2. **Weights ≠ code, and the card body is the source.** An Apache-2.0
   repository can host NC weights. Read the weights license from the
   model-card body of the exact checkpoint revision used, and pin the
   revision.
3. **Provenance matters.** Training-data terms of upstream checkpoints
   can restrict downstream commercial use even when the weights
   license looks permissive; record what is known and flag gaps.
4. **NC/ND never ships.** Components with NC/ND weights may at most be
   internal tools or internal quality references after explicit legal
   review (as with the MMS aligner and OmniVoice); they never enter
   released weights, their training data, or distillation targets.
5. **The deny-list is absolute.** No maintainer sign-off overrides it;
   changing it requires a new ADR.
6. **Re-verify at release.** The release checklist re-reads every row
   used by the released model
   ([release guide](../how-to/release-to-hugging-face.md)).
7. **No from-scratch fallback in Phase 1.** If no base clears the gate
   and the pilot measurements, the release slips; from-scratch training
   is Phase 2 research ([ADR 0010](../adr/0010-adapt-permissive-bases.md)).

## Related pages

- [Data sources](../data/sources.md) — the same gate for datasets.
- [Models](../explanation/models.md) — where each component fits.
- [ADR 0005](../adr/0005-open-model-closed-service.md) — the licensing
  split this table enforces.
- [ADR 0014](../adr/0014-licensing-gate.md) — the gate fields and lists
  this page enforces.
- [Research basis](../explanation/research-basis.md) — the public
  summary of the SOTA review behind these lists.
