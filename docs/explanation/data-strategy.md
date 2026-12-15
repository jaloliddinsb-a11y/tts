---
title: Data strategy
description: Where Tajik TTS training data comes from, how it is cleaned, and the licensing and consent rules that gate every source.
---

# Data strategy

Tajik is a low-resource language for speech. The data strategy combines
transfer from closely resourced languages, verified open corpora, and
own consented recordings — in that order of leverage. This page
explains the plan; the live status of every source is in
[data sources](../data/sources.md), and every dataset used ships a
[datasheet](../data/datasheet-template.md).

## Transfer languages

- **Persian (fa)** is the closest language to Tajik in phonology and
  lexicon. The transfer corpus is **ManaTTS (CC0)**
  ([MahtaFetrat/Mana-TTS](https://huggingface.co/datasets/MahtaFetrat/Mana-TTS)),
  a single-speaker Persian corpus of 114+ h. The vocoder and acoustic
  models are trained/fine-tuned on Tajik + Persian; Persian transfer
  gives the models a prior for sounds and prosody that Tajik data alone
  cannot supply at current scale.
- **Russian** covers loanwords and code-switching, which are frequent
  in real Tajik text.
- **Common Voice** (any locale) is used only after its availability is
  re-verified at Mozilla Data Collective
  ([ADR 0011](../adr/0011-tajik-asr-and-evaluation.md)).
- **Multilingual pretraining sets** are used only with
  commercial-friendly licenses (see the allowlist in
  [CONTRIBUTING.md](https://github.com/jaloliddinsb-a11y/tts/blob/main/CONTRIBUTING.md)).

## Tajik sources

- **FLEURS `tg_tj` is evaluation only** — never training data for
  released weights ([ADR 0011](../adr/0011-tajik-asr-and-evaluation.md)).
- **The largest known Tajik corpus is blocked**:
  [Peacockery/tajik-asr-corpus-v3](https://huggingface.co/datasets/Peacockery/tajik-asr-corpus-v3)
  (1,071 h) may not train released weights until a legal review of the
  underlying YouTube audio. Its CC-BY-4.0 license covers the labels
  only; the audio rights are unresolved. It is the training corpus of
  both Tajik ASRs used in cleaning and evaluation.
- **Other open corpora**: each must be verified for availability,
  hours, and license before use. Some widely assumed sources may not
  exist for Tajik at all; the sources table records "to verify" rather
  than guessing.
- **Own studio recordings**: 2–4 professional voices × 20–40 hours
  each (estimate) for preset voices, with signed release forms
  **before** recording
  ([speaker release template](../legal/speaker-release-template.md)).
- **Pilot first**: before ordering the full studio set, record one
  pilot voice (1 speaker × 10–20 hours, estimate) and measure quality.
  The same pilot set is the adaptation data for both model families
  ([ADR 0010](../adr/0010-adapt-permissive-bases.md)). The pilot
  validates the recording chain, the frontend, and the training recipe
  cheaply; the full set is ordered only after the pilot passes. The
  studio procedure, prompt-set validation, and QC thresholds are in
  [record a pilot voice](../how-to/record-a-pilot-voice.md).
  Published by others, the size is plausible: an
  [Irish adaptation of Qwen3-TTS](https://arxiv.org/abs/2610.38384)
  reached CER 0.225 from 12.8 h (0.159 after one rejection
  fine-tuning round), and a
  [Tajik ASR fine-tune](https://huggingface.co/Peacockery/omni-ctc-300m-tajik)
  matched 1,070 h with 5.8 h on read speech (CER 4.88 vs 4.90) — but
  not on conversational speech (WER 49.89 vs 37.65). Studio hours buy
  prosody and robustness, not basic intelligibility.
- **Crowd-recorded long tail**: a recording app for volunteer voices
  (planned), with the same consent rules as studio recordings.

## Cleaning pipeline

```mermaid
flowchart TD
    raw["Raw audio + text"] --> vad["VAD segmentation"]
    vad --> asr["ASR re-transcription<br/>Tajik ASR (cleaning role)"]
    asr --> align["Forced alignment<br/>CTC adapter (caller-supplied model)"]
    align --> cer["CER filter<br/>drop mismatched segments"]
    cer --> quality["Quality filter<br/>DNSMOS / SNR checks"]
    quality --> spk["Speaker clustering"]
    spk --> shards["WebDataset shards"]
```

Design points:

- **The segmentation, quality-filtering, sharding, and datasheet stages
  are implemented** in the `multivoice-data` package
  ([prepare a dataset](../how-to/prepare-a-dataset.md),
  [data pipeline reference](../reference/data-pipeline.md)). The default
  VAD is a numpy energy + spectral-flatness detector with hysteresis; an
  optional Silero VAD adapter (MIT) sits behind an extra. Quality filters
  are typed and report stable reason codes, and every run emits a
  datasheet whose computed stats are measured and whose human fields are
  marked for the maintainer. ASR re-transcription and speaker clustering
  remain planned (Phase 1); until they land, recordings that yield
  several segments need transcripts attached per segment before
  filtering.
- **Whisper is not used for Tajik** — neither to judge Tajik output nor
  to clean Tajik data. Its published FLEURS WER for Tajik is
  [85.8% (large-v2)](https://arxiv.org/abs/2212.04356), which makes its
  judgments noise for this language
  ([ADR 0011](../adr/0011-tajik-asr-and-evaluation.md)).
- **Cleaning uses the Tajik ASRs**:
  [alphacep/vosk-model-tajik](https://huggingface.co/alphacep/vosk-model-tajik)
  and
  [Peacockery/omni-ctc-300m-tajik](https://huggingface.co/Peacockery/omni-ctc-300m-tajik)
  (both Apache-2.0). Their published FLEURS WERs (12.43% and 17.17%,
  reported by the model authors) bound cleaning quality: on
  conversational audio this class of models scores 26–62% WER
  ([survey](https://raw.githubusercontent.com/alphacep/awesome-speech/main/tajik.md)),
  so aggressive CER filtering on noisy audio would discard good
  speech; native spot-checks stay in the loop.
- **No circularity between cleaning and evaluation.** The ASR used to
  clean data or shape rewards is **never** the ASR used for the
  reported CER. With two Tajik ASRs, one cleans and the other reports;
  the assignment is fixed per release and recorded in the model card.
- **Every reported CER ships with its ground-truth floor**: the same
  evaluation ASR's error rate on the reference recordings of the same
  texts ([evaluation reference](../reference/evaluation.md)).
- **Contamination is checked before FLEURS numbers are trusted.** Both
  Tajik ASRs were trained on
  [tajik-asr-corpus-v3](https://huggingface.co/datasets/Peacockery/tajik-asr-corpus-v3),
  which contains FLEURS `tg_tj` material. The independent golden test
  set remains the primary evaluation.
- **Forced alignment is model-agnostic.** The `CtcForcedAligner`
  adapter in `multivoice-data` wraps CTC forced alignment and takes any
  emission model the caller supplies; it ships no weights. The MMS CTC
  aligner supports Tajik, but its weights are CC-BY-NC: an internal
  data-preparation tool at most, after explicit legal review, and never
  in released weights, their training data, or distillation targets
  ([ADR 0014](../adr/0014-licensing-gate.md),
  [third-party models](../legal/third-party-models.md)). Permissive
  Tajik alignment weights are **to be evaluated** — the two Apache-2.0
  Tajik ASRs above are candidates, with terms and alignment quality
  verified before use. Alignment quality is spot-checked by native
  speakers on a sample.
- **Quality filters are informative, not decisive.** DNSMOS/UTMOS-style
  scores gate obvious junk out of training data, but they are never
  release criteria, rewards, or gates for models.
- **Speaker clustering** separates voices for preset training and for
  speaker-encoder training, and detects mislabeled multi-speaker
  segments.
- **WebDataset shards** make training I/O sequential and cacheable —
  required for Colab, where shards are copied to local disk at session
  start instead of streamed from Drive
  ([train on Colab](../how-to/train-on-colab.md)). The shard writer,
  reader, and checksum index are in `multivoice-data`
  ([data pipeline reference](../reference/data-pipeline.md)).

## Licensing and consent rules

- Every source is recorded in [data sources](../data/sources.md) with
  a license and a status (verified / to verify / blocked / rejected)
  **before use**. No invented hours: unknown means "unknown, to verify".
- License allowlist for training released weights: CC0, CC-BY 4.0,
  Apache-2.0, MIT, BSD, and similar permissive licenses; CC-BY-SA with
  maintainer review; **never** NC or ND licenses or unclear provenance
  ([CONTRIBUTING.md](https://github.com/jaloliddinsb-a11y/tts/blob/main/CONTRIBUTING.md)).
- Every voice requires consent: signed release forms for studio and
  volunteer recordings
  ([speaker release template](../legal/speaker-release-template.md));
  the consent terms must allow the intended release license. The
  cloning consent lifecycle is separate and stricter
  ([voice cloning and consent](voice-cloning-and-consent.md)).
- Every dataset gets a datasheet (Gebru et al.) covering motivation,
  composition, collection, consent, preprocessing, uses, distribution,
  and maintenance.
- Third-party model checkpoints follow their own gate:
  [third-party models](../legal/third-party-models.md).

## Evaluation data is separate

The golden test set (~1–2 hours, estimate) is built independently of
training data: numbers, dates, money, loanwords, izofa, names, long
sentences, recorded/annotated with consenting annotators. FLEURS `tg_tj`
may be used for evaluation only, and its numbers require a
contamination check because both Tajik ASRs trained on a corpus that
includes FLEURS material ([ADR 0011](../adr/0011-tajik-asr-and-evaluation.md)).
The golden set is published as `multivoice/multivoice-golden-testset-tg`
on Hugging Face Hub at release
([release guide](../how-to/release-to-hugging-face.md)).
Training on the test set, or selecting models by test-set overfitting,
defeats the eval gate; the composition and protocol are in the
[evaluation reference](../reference/evaluation.md).
