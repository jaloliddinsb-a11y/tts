---
title: Architecture
description: MultiVoice system overview - components, data flow, design principles, and the phase map.
---

# Architecture

This page explains how MultiVoice fits together: the open packages in
this repository, the hosted MultiVoice Cloud service, and the data
flows between them. For the decisions behind the design, see the
[ADRs](../adr/README.md).

## Components

All packages are planned; the phase column says when each lands.

| Component | Package | Role | Phase |
|---|---|---|---|
| Text frontend | `multivoice-text` | Normalization, G2P, stress, prosody; registry of language packs (Tajik first) | 1 |
| Models | `multivoice-models` | `multivoice-flow` (Phase 1), `multivoice-lm` (Phase 2), vocoder, speaker encoder, bandwidth extension, audio render | 1–2 |
| Inference server | `multivoice-server` | Local/self-hosted synthesis server | 1 |
| Python SDK | `multivoice-sdk` (module `multivoice`) | Client of the MultiVoice Cloud API | 1 |
| Local MCP server | `multivoice-mcp` | stdio MCP server; a client of the cloud API, not a local inference wrapper | 1 |
| Training recipes | `notebooks/` + package code | Thin Colab notebooks; resumable, portable recipes | 1 |
| Evaluation suite | part of `multivoice-models` | CER, speaker similarity, quality, latency; golden test sets per language | 1 |

MultiVoice Cloud is a separate, hosted product built on these models.
From this repository's point of view it is a black box with a public
contract:

- REST API: `https://voice.ebusinessglobe.com/api/v1`
  ([reference](../reference/cloud-api.md)).
- Remote MCP endpoint: `https://voice.ebusinessglobe.com/mcp`
  (Phase 2; [how-to](../how-to/use-mcp.md)).

## Synthesis data flow

Both model families consume the same phoneme stream and share the
vocoder, speaker encoder, and watermark.

```mermaid
flowchart LR
    text["Text (language: tg)"] --> frontend["multivoice-text<br/>normalize, G2P, stress"]
    frontend --> flow["multivoice-flow<br/>flow-matching DiT"]
    frontend --> lm["multivoice-lm<br/>speech LM + token-to-mel flow"]
    prompt["Speaker prompt / embedding"] --> flow
    prompt --> lm
    flow --> mel["24 kHz log-mel"]
    lm --> mel
    mel --> vocoder["Vocos-style iSTFT vocoder"]
    vocoder --> render["audio-render<br/>BWE, loudness, spatial"]
    render --> watermark["AudioSeal watermark"]
    watermark --> audio["Output audio"]
```

The `audio-render` stage (bandwidth extension, loudness normalization,
spatial rendering) is explained in [audio quality](audio-quality.md).
The watermark is applied to every output; see
[ADR 0006](../adr/0006-watermark-all-outputs.md).

## Training data flow

Training runs on Google Colab by default, with recipes that run
unchanged on rented GPUs ([ADR 0004](../adr/0004-train-on-colab-with-portable-recipes.md)).

```mermaid
flowchart TD
    sources["Verified sources<br/>open corpora + consented recordings"] --> vad["VAD segmentation"]
    vad --> asr["ASR re-transcription (cleaning)"]
    asr --> align["MMS forced alignment"]
    align --> filter["CER + quality filters"]
    filter --> cluster["Speaker clustering"]
    cluster --> shards["WebDataset shards"]
    shards --> cache["Cache to Colab local disk"]
    cache --> train["Resumable training<br/>checkpoints to Drive"]
    train --> eval["Eval gate<br/>independent ASR + native MOS"]
    eval --> release["safetensors release to Hugging Face Hub"]
```

Details of each step, including why cleaning ASR and evaluation ASR
must differ, are in [data strategy](data-strategy.md).

## Client data flow (SDK and MCP)

The SDK and the local MCP server are clients of the hosted API. They
do not run models locally.

```mermaid
flowchart LR
    app["Your application"] --> sdk["multivoice-sdk"]
    client["MCP client<br/>(Claude Desktop, Claude Code, ...)"] --> mcp["multivoice-mcp (stdio)"]
    remote["Remote MCP clients"] --> endpoint["Cloud /mcp endpoint (Phase 2)"]
    sdk --> api["MultiVoice Cloud REST API /api/v1"]
    mcp --> api
    endpoint --> api
    api --> stream["Audio: sync response or SSE / chunked stream"]
```

## Design principles

- **Multilingual by design.** The frontend is a registry of language
  packs (`multivoice_text.languages.tg` first). The phoneme set is
  shared and language-tagged; models take a `language` token; the API
  and MCP take `language` as a BCP 47 tag (default `tg`). Adding a
  language is a documented process, not a fork
  ([how-to](../how-to/add-a-language.md)).
- **One frontend, two model families.** Fast streaming
  (`multivoice-flow`) and premium expressiveness (`multivoice-lm`)
  share the frontend, vocoder, and speaker encoder, so improvements
  compound ([ADR 0002](../adr/0002-hybrid-model-family.md)).
- **Rules first, learning where it pays.** Tajik Cyrillic is
  near-phonemic; rules plus a community lexicon are primary, neural
  components are added only on measured gains
  ([ADR 0003](../adr/0003-tajik-frontend-rules-plus-lexicon.md)).
- **Open models, hosted service.** Code is Apache-2.0; weights carry
  the MultiVoice Model License with use restrictions; the cloud service
  is a separate product ([ADR 0005](../adr/0005-open-model-closed-service.md)).
- **Consent before cloning.** No clone without a verified consent
  lifecycle ([ADR 0007](../adr/0007-consent-required-voice-cloning.md),
  [explanation](voice-cloning-and-consent.md)).
- **Everything is resumable and reproducible.** Colab sessions end;
  checkpoints, data loader state, and configs make every run
  restartable. Checkpoints are safetensors only
  ([ADR 0008](../adr/0008-safetensors-only-checkpoints.md)).
- **Honest status.** Nothing is documented as working before it works;
  targets are labeled as targets, estimates as estimates.
- **License gates.** No dataset or third-party checkpoint is used
  before its license and provenance are recorded
  ([sources](../data/sources.md),
  [third-party models](../legal/third-party-models.md)).

## Phase map

| Capability | Phase |
|---|---|
| Documentation, ADRs, community rules | 0 (now) |
| Tajik frontend, `multivoice-flow`, vocoder, watermark | 1 |
| Two preset voices, cloning beta with consent | 1 |
| Colab recipes, eval suite, golden test set | 1 |
| Server, SDK, local MCP; cloud REST API (Free/Pro) | 1 |
| 48 kHz stereo render for paid plans | 1 |
| `multivoice-lm` HD voices (Business), remote MCP | 2 |
| Binaural and 5.1 rendering, more preset voices | 2 |
| On-device/edge, Ambisonics, more languages, pro SSML editor | 3 |

The full deliverables and exit criteria are in the
[roadmap](../roadmap.md).
