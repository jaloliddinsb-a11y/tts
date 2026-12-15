# MultiVoice

[![CI](https://github.com/jaloliddinsb-a11y/tts/actions/workflows/ci.yml/badge.svg)](https://github.com/jaloliddinsb-a11y/tts/actions)
[![Code license: Apache-2.0](https://img.shields.io/badge/code-Apache--2.0-blue)](LICENSE)
[![Docs](https://img.shields.io/badge/docs-docs%2F-informational)](docs/index.md)

**MultiVoice** is an open, multilingual text-to-speech project that
starts with Tajik and is built to add more languages, especially
under-served ones. It combines a pluggable per-language text frontend
(Tajik first), two model
families, reproducible training recipes, an inference server, a Python
SDK, and an MCP server. The goal is natural, intelligible Tajik speech
that anyone can use, study, and improve.

[MultiVoice Cloud](https://voice.ebusinessglobe.com) is a hosted service built
on these models. It exposes a public REST API
(`https://voice.ebusinessglobe.com/api/v1`) and a remote MCP endpoint
(`https://voice.ebusinessglobe.com/mcp`). This repository contains the
open models and tooling; the hosted service is a separate product.

## Key features

- **Tajik text frontend (`multivoice-text`)** — works today: normalization
  of numbers, money (сомонӣ, дирам), units, and abbreviations; rule-based
  G2P with stress; a community-editable pronunciation lexicon.
  Normalized Tajik Cyrillic graphemes are the primary model input; IPA
  G2P is an optional pronunciation override. Dates, Russian/English
  loanword phonology, and an SSML subset are planned.
- **Two model families** sharing the frontend, vocoder, and speaker
  encoder, both adapted from permissively licensed bases in one Phase 1
  pilot (no from-scratch training in Phase 1):
  - `multivoice-flow` — fast, non-autoregressive flow-matching model with
    chunked streaming and zero-shot voice prompting (planned, Phase 1).
  - `multivoice-lm` — speech-LM pipeline for premium expressiveness and
    voice cloning (planned, Phase 2).
- **Reproducible training (planned)** — resumable recipes and thin Google
  Colab notebooks; the same code runs on any rented GPU.
- **Evaluation suite (planned)** — CER, speaker similarity, quality
  metrics, and a Tajik golden test set; human MOS with native raters is
  the release gate.
- **Tooling** — inference server skeleton (`multivoice-server`), Python
  SDK (`multivoice-sdk`), and a local MCP server (`multivoice-mcp`,
  stdio); the SDK and MCP server are clients of the MultiVoice Cloud
  API, which is not live yet.
- **Responsible use** — consent-gated voice cloning, AudioSeal
  watermarking on every output, and a model license with use
  restrictions.

## Status

**Skeleton packages exist — no trained weights, no audio yet.**

The code skeleton is in place and tested:

- `multivoice-text` works today: Tajik normalization, rule-based G2P,
  stress, and the community lexicon (see Quickstart).
- `multivoice-models` contains interfaces and configs only — no weights
  and no torch dependency yet.
- `multivoice-audio` implements the open audio-render pipeline
  (resampling, loudness normalization, peak limiting, mono-compatible
  stereo).
- `multivoice-data` prepares training data: VAD segmentation, quality
  filtering, speaker-disjoint splits, WebDataset shards, and generated
  datasheets ([guide](docs/how-to/prepare-a-dataset.md)).
- `multivoice-recorder` records pilot voices: an interactive terminal
  loop with immediate quality control, resumable sessions, and
  48 kHz / 24-bit / mono WAV takes with JSON metadata sidecars.
  `scripts/prompt_coverage.py` validates the Tajik prompt set and
  reports phoneme, diphone, and stressed-vowel coverage. The prompt set
  itself is still being prepared, and no pilot audio is recorded yet
  ([how-to](docs/how-to/record-a-pilot-voice.md)).
- `multivoice-server` starts and serves health checks, but `/readyz`
  returns 503 and synthesis returns 501 until weights exist.
- `multivoice-sdk` and `multivoice-mcp` are clients of the MultiVoice
  Cloud API, which is not live yet.
- CI workflows exist and run pytest, ruff, and mypy on Python 3.12 and
  3.13; all packages have tests.

No audio can be synthesized yet.

## Architecture

```mermaid
flowchart LR
    text[Tajik text] --> frontend[multivoice-text]
    frontend --> flow[multivoice-flow]
    frontend --> lm[multivoice-lm]
    flow --> vocoder[Vocos-style vocoder]
    lm --> vocoder
    vocoder --> audio[24 kHz audio + watermark]
    sdk[multivoice-sdk] --> cloud[MultiVoice Cloud API]
    mcp[multivoice-mcp] --> cloud
```

Both model families consume the same normalized grapheme stream from
`multivoice-text` and share the vocoder and speaker encoder.
`multivoice-sdk` and `multivoice-mcp` are clients of the hosted
MultiVoice Cloud API, not local inference wrappers.

## Documentation

The [documentation home](docs/index.md) follows Diátaxis. Key pages:

- [Architecture](docs/explanation/architecture.md) and
  [models](docs/explanation/models.md)
- [Tajik text frontend](docs/explanation/tajik-text-frontend.md)
- [Audio quality](docs/explanation/audio-quality.md)
- [Record a pilot voice](docs/how-to/record-a-pilot-voice.md) and the
  [speaker release template](docs/legal/speaker-release-template.md)
- [Cloud API reference](docs/reference/cloud-api.md)
- [Roadmap](docs/roadmap.md) and [ADRs](docs/adr/README.md)

## Repository layout

```text
packages/
  multivoice-text/     Tajik text frontend: normalization, G2P, stress (works)
  multivoice-models/   model interfaces and configs (no weights yet)
  multivoice-audio/    audio render: resampling, loudness, limiting, stereo
  multivoice-data/     data pipeline: segment, filter, shard, datasheet
  multivoice-recorder/ pilot-voice recorder: capture, QC, resumable sessions
  multivoice-server/   inference server skeleton (synthesis 501 until weights)
  multivoice-sdk/      Python SDK for the MultiVoice Cloud API
  multivoice-mcp/      local MCP server (stdio), client of the Cloud API
notebooks/       Colab notebooks (00_setup.ipynb available)
scripts/         prompt coverage and release tooling (eval gate, Hub upload)
docs/            documentation (Diátaxis), ADRs, contributing guides
rfcs/            design proposals for major changes
```

## Quickstart

### Works today

```bash
uv sync --all-packages
uv run python -m multivoice_text "Салом, ҷаҳон! 31 сомонӣ"
uv run pytest
```

The text frontend prints normalized, spoken-form Tajik text. Tests,
ruff, and mypy pass (`make test`, `make lint`, `make typecheck`).

### Needs weights (Phase 1)

```bash
uv run python -m multivoice_server --port 8000
```

The server starts, but `/readyz` returns 503 and synthesis is
unavailable until trained weights exist. Training will run from the
notebooks in `notebooks/` on Google Colab; every recipe is resumable
(`--resume auto`) and portable to rented GPUs.

## Roadmap

- **Phase 0 (now):** architecture, community rules, documentation, and
  skeleton packages with tests.
- **Phase 1 (MVP):** adaptation pilot (both families, one 10–20 h Tajik
  set), `multivoice-flow` with two preset voices, voice-cloning beta
  with consent verification, inference server, Python SDK, local MCP
  server, Colab training recipes, evaluation suite. MultiVoice Cloud
  launches with a public REST API.
- **Phase 2:** `multivoice-lm` HD voices, post-training (LoRA SFT → RAFT
  → optional DPO), remote MCP endpoint on MultiVoice Cloud, expanded
  evaluation and more preset voices.
- **Phase 3:** on-device/edge inference, more voices, advanced SSML
  editing.

Full deliverables and exit criteria: [docs/roadmap.md](docs/roadmap.md).

## Responsible use

Voice cloning requires the documented consent of the person whose
voice is cloned. Every synthesized output is watermarked (AudioSeal);
verification goes through a hosted API, and the watermark is an
attribution aid, not protection — a motivated attacker can remove it.
Model weights are released under the
[MultiVoice Model License](MODEL_LICENSE.md) (draft),
which includes use-based restrictions: no impersonation without
consent, no fraud, no disinformation presented as real speech. See
[RESPONSIBLE_AI.md](RESPONSIBLE_AI.md) for intended uses, limitations,
and how to report misuse, and [SECURITY.md](SECURITY.md) for reporting
vulnerabilities.

## Contributing

Contributions are welcome: code, Tajik pronunciation lexicon entries,
test sentences, data (with verified licenses and consent), docs, and
translations. Start with [CONTRIBUTING.md](CONTRIBUTING.md) and issues
labeled
[good first issue](https://github.com/jaloliddinsb-a11y/tts/labels/good%20first%20issue).
All participation is covered by the
[Code of Conduct](CODE_OF_CONDUCT.md). Commits require a DCO sign-off
(`git commit -s`).

## License

- **Code:** [Apache-2.0](LICENSE).
- **Model weights:** [MultiVoice Model License](MODEL_LICENSE.md) — a
  permissive license with use-based restrictions (draft, pending legal
  review; no weights are released yet).
- Third-party components retain their own licenses; provenance is
  tracked in
  [docs/legal/third-party-models.md](docs/legal/third-party-models.md)
  (entries verified before use).

Released weights will be published on Hugging Face Hub in safetensors
format with model cards; cloning-capable models will be gated behind
acceptance of the consent policy and the model license. Links will
appear here once the repositories exist.

## Citation

If you use MultiVoice in research, please cite it via
[CITATION.cff](CITATION.cff):

```bibtex
@software{multivoice,
  title   = {MultiVoice: open multilingual text-to-speech, starting with Tajik},
  author  = {{The MultiVoice Authors}},
  year    = {2026},
  version = {0.0.0},
  url     = {https://github.com/jaloliddinsb-a11y/tts}
}
```

## Translations

- [Русский](README.ru.md)
- [Тоҷикӣ](README.tg.md)

The English README is the source of truth; translations follow it.
