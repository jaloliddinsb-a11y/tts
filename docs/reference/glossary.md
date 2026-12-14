---
title: Glossary
description: Definitions of the terms used across MultiVoice documentation.
---

# Glossary

Terms used across the MultiVoice docs, in alphabetical order.

| Term | Definition |
|---|---|
| Ambisonics (AmbiX) | Full-sphere surround audio format; AmbiX is the open channel ordering/ordering convention. Planned Phase 3 for VR/360 video. |
| AudioSeal | Meta's audio watermarking model (MIT); embedded in every MultiVoice output, detector published. |
| BCP 47 | The IETF standard for language tags (for example `tg`, `fa`, `ru`). The API and MCP `language` parameter uses it. |
| BWE | Bandwidth extension: reconstructing higher-frequency content, here 24 → 48 kHz for paid audio tiers. |
| CER | Character error rate: edit distance between reference text and ASR transcription, divided by reference length. Intelligibility metric. |
| CFG | Classifier-free guidance: steering generation toward the text/speaker condition by contrasting conditioned and unconditioned predictions. |
| CMOS | Comparative mean opinion score: paired A/B listening rating on a −3…+3 scale. |
| Consent challenge | A randomly generated phrase, time-limited, that a speaker must read aloud to prove liveness and consent before a voice clone is created. |
| DiT | Diffusion Transformer: transformer backbone for diffusion/flow-matching generation; used by `multivoice-flow`. |
| DCO | Developer Certificate of Origin: per-commit sign-off (`git commit -s`) required on every contribution. |
| DNSMOS | Microsoft's non-intrusive speech quality predictor; informative only in MultiVoice, never a release gate. |
| ECAPA-TDNN | A speaker-embedding architecture; candidate for the shared speaker encoder. |
| EMA | Exponential moving average of model weights; the EMA copy is evaluated and released. |
| Entitlement | A typed plan limit (for example `audio_quality`, `concurrent_streams`) enforced by the cloud service; operator-configurable. |
| Flow matching | A generative training objective that learns a velocity field transporting noise to data; basis of both MultiVoice acoustic models. |
| G2P | Grapheme-to-phoneme conversion: written text to pronunciation. Rules + lexicon primary in MultiVoice; neural optional. |
| Golden test set | A fixed, versioned evaluation set (~1–2 h per language) covering numbers, dates, money, loanwords, izofa, names, long sentences; never used for training. |
| HRTF | Head-related transfer function: filtering that simulates how ears receive sound from a direction; used for binaural rendering. |
| iSTFT | Inverse short-time Fourier transform; the Vocos-style vocoder generates spectral parameters and reconstructs audio via iSTFT. |
| Izofa | The Tajik/Persian linking suffix -и joining nouns to modifiers/possessors («китоби хуб»); unstressed. |
| Language pack | A module implementing the `LanguagePack` interface (`normalize`, `phonemize`, `stress`, `lexicon`) for one language; Tajik (`tg`) is first. |
| LUFS | Loudness units relative to full scale; EBU R128 loudness measurement. MultiVoice targets −16 LUFS for speech. |
| MCP | Model Context Protocol: a standard for connecting AI clients to tools. MultiVoice ships a local stdio server and a remote endpoint. |
| Mel spectrogram | A time-frequency representation on the perceptual mel scale; the models generate 24 kHz log-mel with 100 bins. |
| MMS | Meta's Massively Multilingual Speech project; its CTC aligner supports Tajik and is used for forced alignment in data cleaning. |
| MOS | Mean opinion score: 1–5 naturalness rating by human listeners; native-rater MOS is the release gate. |
| NFE | Number of function evaluations: model forward passes per generation. Distillation targets 4–8 NFE for `multivoice-flow`. |
| NFC | Unicode Normalization Form C (canonical composition); applied to all input so decomposed ӣ/ӯ compare equal to precomposed forms. |
| ONNX | Open Neural Network Exchange: export format for flow and vocoder deployment (with TensorRT). |
| OpenRAIL-M | A family of responsible-AI model licenses with use-based restrictions; the MultiVoice Model License is modeled on it but is not the official text. |
| PCM | Pulse-code modulation: uncompressed audio samples; `pcm16` is signed 16-bit little-endian. |
| Rectified flow | A flow-matching variant that learns straighter transport paths, enabling few-step generation. |
| RTF | Real-time factor: synthesis wall time divided by audio duration; below 1 means faster than real time. |
| safetensors | A tensor-only, non-executable checkpoint format; the only format MultiVoice saves or loads. |
| SECS | Speaker embedding cosine similarity: cosine between speaker embeddings of reference and synthesized audio. |
| SMOS | Similarity mean opinion score: 1–5 "same speaker?" rating for cloning. |
| SSE | Server-Sent Events: one-way HTTP streaming; used by `POST /synthesize/stream`. |
| SSML | Speech Synthesis Markup Language; MultiVoice supports a subset (`sub`, `phoneme`, `break`, `emphasis`). |
| Sway sampling | A non-uniform timestep sampling schedule for few-step flow inference. |
| TTS | Text-to-speech. |
| UTMOS | A learned MOS predictor; informative only, biased for low-resource languages. |
| VAD | Voice activity detection: splitting raw audio into speech segments in the data pipeline. |
| ViSQOL | Virtual Speech Quality Objective Listener: intrusive quality metric used for 48 kHz render evaluation. |
| Vocoder | The model converting mel spectrograms to waveforms; shared by both families (Vocos-style). |
| WavLM | Microsoft's self-supervised speech model; basis for speaker similarity evaluation (WavLM-TDNN). |
| WebDataset | A tar-shard dataset format for sequential, cacheable training I/O; used for all training data. |
| Zero-shot cloning | Speaking in a new voice from a short reference prompt (3–15 s) without per-speaker training; consent-gated. |
