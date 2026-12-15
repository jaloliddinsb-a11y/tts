---
title: MultiVoice documentation
description: Documentation home for MultiVoice, an open multilingual text-to-speech project starting with Tajik.
---

# MultiVoice documentation

MultiVoice is an open, multilingual text-to-speech project. Tajik is the
first language; the architecture is language-pluggable from day one.
This site documents the open models and tooling in the
[public repository](https://github.com/jaloliddinsb-a11y/tts).

[MultiVoice Cloud](https://voice.ebusinessglobe.com) is a hosted service
built on these models. It exposes a public REST API
(`https://voice.ebusinessglobe.com/api/v1`) and a remote MCP endpoint
(`https://voice.ebusinessglobe.com/mcp`). The hosted service is a
separate product; its internals are not documented here.

!!! note "Status: Phase 0"

    No trained weights exist yet. Packages, notebooks, and the hosted
    API land in later phases; pages mark planned features with
    "planned (Phase N)". See the [roadmap](roadmap.md).

## Where to start

The documentation follows [Diátaxis](https://diataxis.fr/): each page
has one mode — explanation, how-to, or reference.

### Understand the system (explanation)

- [Architecture](explanation/architecture.md) — components, data flow,
  design principles, phase map.
- [Tajik text frontend](explanation/tajik-text-frontend.md) —
  normalization, graphemes, stress, SSML.
- [Models](explanation/models.md) — `multivoice-flow` and
  `multivoice-lm`, and why the family is hybrid.
- [Audio quality](explanation/audio-quality.md) — the render pipeline
  and quality tiers (mono synthesis, stereo rendering, 48 kHz).
- [Voice cloning and consent](explanation/voice-cloning-and-consent.md)
  — consent lifecycle and abuse threat model.
- [Data strategy](explanation/data-strategy.md) — transfer languages,
  cleaning pipeline, pilot voice, licensing.

### Do a task (how-to)

- [Record a pilot voice](how-to/record-a-pilot-voice.md) — studio
  recording of the Tajik pilot set with immediate quality control.
- [Train on Colab](how-to/train-on-colab.md) — resumable training on
  Google Colab and rented GPUs.
- [Add a pronunciation](how-to/add-pronunciation.md) — contribute a
  lexicon entry.
- [Add a language](how-to/add-a-language.md) — add a language pack.
- [Use the cloud API](how-to/use-the-cloud-api.md) — synthesize speech
  over REST or the Python SDK.
- [Use MCP](how-to/use-mcp.md) — connect MCP clients to MultiVoice.
- [Release to Hugging Face](how-to/release-to-hugging-face.md) —
  publish model weights.

### Look up facts (reference)

- [Cloud API reference](reference/cloud-api.md) and the
  [OpenAPI 3.1 spec](reference/openapi.yaml).
- [Configuration](reference/configuration.md) — planned training and
  inference keys.
- [Evaluation](reference/evaluation.md) — metrics, protocols, release
  gates.
- [Glossary](reference/glossary.md).

### Models, data, and decisions

- Model cards: [multivoice-flow](model-cards/multivoice-flow.md),
  [multivoice-lm](model-cards/multivoice-lm.md) (not yet trained).
- [Data sources](data/sources.md) and the
  [datasheet template](data/datasheet-template.md).
- [Third-party model provenance](legal/third-party-models.md) and the
  [speaker release template](legal/speaker-release-template.md).
- [Architecture decision records](adr/README.md).
- [Roadmap](roadmap.md).

## Contributing to the docs

Docs are code: they change in the same PR as the code and pass the same
review bar. Read the
[documentation guide](contributing/documentation-guide.md) before
writing. English is the source of truth; Tajik and Russian translations
follow it.
