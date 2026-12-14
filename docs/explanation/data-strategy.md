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
  lexicon, and has large CC0 corpora (Mozilla Common Voice Persian).
  The vocoder and acoustic models are trained/fine-tuned on Tajik +
  Persian; Persian pretraining gives the models a strong prior for
  sounds and prosody that Tajik data alone cannot supply at current
  scale.
- **Russian** covers loanwords and code-switching, which are frequent
  in real Tajik text.
- **Multilingual pretraining sets** are used only with
  commercial-friendly licenses (see the allowlist in
  [CONTRIBUTING.md](https://github.com/jaloliddinsb-a11y/tts/blob/main/CONTRIBUTING.md)).

## Tajik sources

- **Open corpora**: Common Voice, FLEURS, and other open sets — each
  must be verified for availability, hours, and license before use.
  Some widely assumed sources may not exist for Tajik at all; the
  sources table records "to verify" rather than guessing.
- **Own studio recordings**: 2–4 professional voices × 20–40 hours
  each (estimate) for preset voices, with signed release forms
  **before** recording.
- **Pilot first**: before ordering the full studio set, record one
  pilot voice (1 speaker × 10–20 hours, estimate) and measure quality.
  The pilot validates the recording chain, the frontend, and the
  training recipe cheaply; the full set is ordered only after the
  pilot passes.
- **Crowd-recorded long tail**: a recording app for volunteer voices
  (planned), with the same consent rules as studio recordings.

## Cleaning pipeline

```mermaid
flowchart TD
    raw["Raw audio + text"] --> vad["VAD segmentation"]
    vad --> asr["ASR re-transcription<br/>Whisper large-v3 (cleaning)"]
    asr --> align["Forced alignment<br/>MMS CTC aligner (supports Tajik)"]
    align --> cer["CER filter<br/>drop mismatched segments"]
    cer --> quality["Quality filter<br/>DNSMOS / SNR checks"]
    quality --> spk["Speaker clustering"]
    spk --> shards["WebDataset shards"]
```

Design points:

- **Forced alignment uses MMS (CTC)**, which supports Tajik, rather
  than an aligner that does not. Alignment quality is spot-checked by
  native speakers on a sample.
- **No circularity between cleaning and evaluation.** The ASR used to
  clean data (Whisper large-v3) is **not** the ASR used to evaluate
  released models. Evaluation uses an independent ASR — a Tajik ASR
  when one is available, otherwise a different model not used in
  cleaning. If both roles ever fall back to the same model family,
  the limitation is stated in the eval report; human evaluation
  remains the release gate regardless.
- **Quality filters are informative, not decisive.** DNSMOS/UTMOS-style
  scores gate obvious junk out of training data, but they are not
  release criteria for models.
- **Speaker clustering** separates voices for preset training and for
  speaker-encoder training, and detects mislabeled multi-speaker
  segments.
- **WebDataset shards** make training I/O sequential and cacheable —
  required for Colab, where shards are copied to local disk at session
  start instead of streamed from Drive
  ([train on Colab](../how-to/train-on-colab.md)).

## Licensing and consent rules

- Every source is recorded in [data sources](../data/sources.md) with
  a license and a status (verified / to verify / rejected) **before
  use**. No invented hours: unknown means "unknown, to verify".
- License allowlist for training released weights: CC0, CC-BY 4.0,
  Apache-2.0, MIT, BSD, and similar permissive licenses; CC-BY-SA with
  maintainer review; **never** NC or ND licenses or unclear provenance
  ([CONTRIBUTING.md](https://github.com/jaloliddinsb-a11y/tts/blob/main/CONTRIBUTING.md)).
- Every voice requires consent: signed release forms for studio and
  volunteer recordings; the consent terms must allow the intended
  release license. The cloning consent lifecycle is separate and
  stricter ([voice cloning and consent](voice-cloning-and-consent.md)).
- Every dataset gets a datasheet (Gebru et al.) covering motivation,
  composition, collection, consent, preprocessing, uses, distribution,
  and maintenance.
- Third-party model checkpoints follow their own gate:
  [third-party models](../legal/third-party-models.md).

## Evaluation data is separate

The golden test set (~1–2 hours, estimate) is built independently of
training data: numbers, dates, money, loanwords, izofa, names, long
sentences, recorded/annotated with consenting annotators. It is
published as `multivoice/multivoice-golden-testset-tg` on Hugging Face
Hub at release ([release guide](../how-to/release-to-hugging-face.md)).
Training on the test set, or selecting models by test-set overfitting,
defeats the eval gate; the composition and protocol are in the
[evaluation reference](../reference/evaluation.md).
