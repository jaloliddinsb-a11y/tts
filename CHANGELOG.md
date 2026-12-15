# Changelog

All notable changes to this project are documented in this file.

The format is based on
[Keep a Changelog 1.1.0](https://keepachangelog.com/en/1.1.0/), and
this project adheres to [Semantic Versioning](https://semver.org/).
Model releases use the same version string in the GitHub release, this
changelog, and the model repository.

## [Unreleased]

### Added

- Initial architecture and community documentation: READMEs (English,
  Russian, Tajik), contributing guide, governance, maintainers,
  security policy, support guide, responsible-AI policy, draft MultiVoice
  Model License, RFC process and template, documentation and code
  style guides, ADR process and first ADR, issue forms, PR template,
  CODEOWNERS, Dependabot configuration, label set, and citation
  metadata.
- ADRs 0010–0014 from the SOTA research review
  ([public summary](docs/explanation/research-basis.md)): adaptation of
  permissive bases in one Phase 1 pilot (no from-scratch training),
  Tajik ASRs for cleaning and evaluation with CER floors and
  contamination checks, graphemes-first input with IPA overrides,
  private watermark detector with hosted verification, and the extended
  licensing gate with deny-list.
- Public research-basis summary of the SOTA review, with primary
  sources, unverified/vendor-reported claims, and open questions;
  deny-list and counsel entries now carry concrete reasons and
  primary-source links.
- Skeleton uv workspace packages, each with tests: `multivoice-text`
  (working Tajik frontend: normalization, rule-based G2P, stress,
  community lexicon), `multivoice-models` (interfaces and configs, no
  weights), `multivoice-audio` (resampling, loudness normalization, peak
  limiting, mono-compatible stereo render), `multivoice-server`
  (health/readiness live, synthesis 501 until weights land),
  `multivoice-sdk` and `multivoice-mcp` (clients of the MultiVoice Cloud
  API, which is not live yet).
- uv workspace (`pyproject.toml`, `uv.lock`), Makefile, pre-commit and
  editor configuration; CI workflows (pytest/ruff/mypy on Python 3.12
  and 3.13, docs build, CodeQL, DCO, labels, Hugging Face release);
  release tooling in `scripts/` (evaluation gate check, Hub upload);
  `notebooks/00_setup.ipynb`.
- `multivoice-data` package and `multivoice-data` CLI: energy +
  spectral-flatness VAD with hysteresis and silence-based segmentation
  (optional Silero VAD adapter behind the `vad` extra), typed quality
  filters with reason codes and loudness normalization reusing
  `multivoice-audio`, speaker-disjoint hash splits and JSONL manifests,
  a model-agnostic CTC forced-alignment adapter behind the `align`
  extra (no weights shipped), deterministic WebDataset tar shards with
  sha256 index, and generated datasheets with computed statistics.
  Guides: [prepare a dataset](docs/how-to/prepare-a-dataset.md) and
  [data pipeline reference](docs/reference/data-pipeline.md).
- Pilot-voice recording kit: `multivoice-recorder` (interactive terminal
  recorder with immediate quality control, resumable sessions, and
  48 kHz / 24-bit / mono WAV takes with JSON metadata sidecars) and
  `scripts/prompt_coverage.py` (prompt-set validation plus phoneme,
  diphone, and stressed-vowel coverage, with greedy subset selection).
- Tajik recording prompt set under `data/recording/tg` (3,883 original
  sentences in ten categories, CC0-1.0, draft pending native-speaker
  review) with a generated coverage report; `.gitignore` keeps
  recordings and consent material out of the public repository.
- Recording documentation:
  [record a pilot voice](docs/how-to/record-a-pilot-voice.md) and the
  [speaker release template](docs/legal/speaker-release-template.md)
  (English and Russian; Tajik pending native and legal review), linked
  from the data strategy, data sources, documentation home, and README.

### Changed

- Documentation updated to the accepted research decisions: adaptation
  pilot replaces from-scratch Phase 1 training; Whisper excluded for
  Tajik; FLEURS `tg_tj` evaluation only; tajik-asr-corpus-v3 blocked
  pending legal review; ManaTTS (CC0) for Persian transfer; native
  48 kHz preferred with BWE fallback; consent adds anti-spoofing, replay
  detection, and abstain-to-human-review; watermark described honestly
  as an attribution aid.
- READMEs (English, Russian, Tajik) updated to reflect the existing
  code: status states plainly that skeleton packages exist but no
  audio can be synthesized yet (no trained weights), repository layout
  lists the actual packages plus `multivoice-audio` and `scripts/`, and
  the quickstart is split into "works today" (sync, text frontend,
  tests) and "needs weights (Phase 1)".

### Fixed

- Recorder quality control no longer reports negative trailing silence
  for takes shorter than one 20 ms analysis frame.
