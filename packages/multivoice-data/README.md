# multivoice-data

Speech data pipeline for MultiVoice (Apache-2.0): turns raw recordings
into a clean, documented, sharded training set that `multivoice-flow`
reads. Core runtime is numpy + soundfile plus the workspace packages
`multivoice-audio` (resampling, loudness, true-peak limiting) and
`multivoice-text` (normalization, phonemes); no GPL/NC dependencies.

## Modules

- `manifest` — typed utterance records, JSONL I/O with schema
  validation, deterministic speaker-disjoint train/dev/test splits
  (SHA-256 of the speaker ID).
- `vad` — `VoiceActivityDetector` protocol; numpy energy +
  spectral-flatness detector with hysteresis; `segment()` cuts long
  recordings at silences with min/max lengths. Optional `SileroVad`
  adapter (Silero VAD v5 ONNX, MIT) behind the `vad` extra
  (onnxruntime, MIT); the model file is supplied by the caller.
- `quality` — typed filters with reason codes (duration, clipping,
  SNR estimate, loudness, silence ratio, speech rate, sample rate,
  channels), a documented `QualityPolicy`, and loudness normalization
  to a target LUFS via `multivoice-audio`.
- `align` — `Aligner` protocol, `UniformAligner` baseline, and
  `CtcForcedAligner` around `torchaudio.functional.forced_align`
  behind the `align` extra (torch BSD-3-Clause, torchaudio
  BSD-2-Clause). MMS-FA weights are CC-BY-NC and never ship
  (ADR 0014); permissive Tajik alignment weights are to be evaluated.
- `shard` — deterministic WebDataset-compatible tar shards
  (`{key}.flac`/`.wav`, `{key}.json`, optional `{key}.phonemes.txt`)
  written with stdlib `tarfile`, plus `index.json` with sha256
  checksums and a reader for round trips.
- `datasheet` — Markdown datasheet following
  `docs/data/datasheet-template.md`; computed stats are measured,
  human fields are marked for the dataset maintainer.
- `cli` — `multivoice-data segment|filter|shard|datasheet|run` with a
  TOML config (stdlib `tomllib`), progress output, and idempotent
  re-runs keyed by content hashes.

## Usage

```bash
uv sync --all-packages
uv run multivoice-data run --config pipeline.toml
```

See `docs/how-to/prepare-a-dataset.md` for the full workflow and
`docs/reference/data-pipeline.md` for the config and CLI reference.

## Optional extras

```bash
uv sync --package multivoice-data --extra vad    # onnxruntime (MIT) for SileroVad
uv sync --package multivoice-data --extra align  # torch + torchaudio for CtcForcedAligner
```

The core and the test suite run on CPU without either extra.
