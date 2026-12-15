---
title: Data pipeline
description: multivoice-data CLI, TOML config keys and defaults, manifest schema, quality reason codes, and shard format.
---

# Data pipeline

Reference for the `multivoice-data` package: CLI, configuration,
manifest schema, filter reason codes, and shard format. The workflow is
in [prepare a dataset](../how-to/prepare-a-dataset.md); the design is in
[data strategy](../explanation/data-strategy.md).

## CLI

Console script `multivoice-data` (also `python -m multivoice_data`).
Every subcommand takes `--config FILE` (TOML). Progress goes to stdout;
errors go to stderr with exit code 1 (argument errors exit 2).

| Subcommand | Input | Output |
|---|---|---|
| `segment` | recordings + transcripts TSV | `work/segments/`, `work/segments.jsonl` |
| `filter` | `work/segments.jsonl` | `work/normalized/`, `work/accepted.jsonl`, `work/rejected.jsonl` |
| `shard` | `work/accepted.jsonl` | `work/shards/*.tar`, `work/shards/index.json` |
| `datasheet` | `work/accepted.jsonl`, `work/rejected.jsonl` | `work/datasheet.md` |
| `run` | recordings + transcripts TSV | all of the above, in order |

Re-runs are idempotent: `segment` and `filter` skip items whose input
content hash and step parameters match `work/cache.json`, and reuse a
cached item only while its output files still match their recorded
hashes (an overwritten file is rebuilt). The cache key covers every
output-affecting input: audio content, file name, utterance identity,
source, license, and all relevant config values; segmentation entries
also carry a schema version, so entries from an older release are
recomputed. `shard` skips when `index.json` records the current
fingerprint (manifest, per-sample audio content hashes, and shard
settings), all checksums verify, and the archives hold exactly the
accepted samples (an incomplete index triggers a rebuild and never
deletes anything). A rebuild writes a complete replacement set to a
temporary directory, publishes it, and removes obsolete managed
`<prefix>-NNNNN.tar` files in the shard directory, including archives
named by the previous index under another prefix (never other files),
even on a cache hit and when the previous index is legacy or unreadable.
`datasheet` regenerates deterministically.

## Transcripts format

TSV, UTF-8, no header, three tab-separated columns: audio filename
(relative to `input.recordings_dir`), speaker ID, raw text. Blank lines
and lines starting with `#` are ignored. The text column may be empty;
untexted segments are rejected by the `speech_rate` filter. Duplicate
audio filenames are an error.

## Config keys

Relative paths resolve against the config file's directory. Unknown
sections or keys are errors.

### [input]

| Key | Type | Default | Notes |
|---|---|---|---|
| `recordings_dir` | string | required | directory with WAV/FLAC recordings |
| `transcripts` | string | required | transcripts TSV path |
| `language` | string | required | BCP 47 tag; text frontend applies when a pack exists |
| `source` | string | required | source name recorded in manifest and datasheet |
| `license` | string | required | audio license, verified in data sources before use |

### [output]

| Key | Type | Default | Notes |
|---|---|---|---|
| `work_dir` | string | `"work"` | all artifacts land here |
| `sample_rate` | integer | 24000 | target rate; input is resampled via soxr |
| `target_lufs` | float | -16.0 | loudness target (multivoice-audio approximation) |
| `shard_mb` | float | 256.0 | target shard size in MB |
| `audio_format` | string | `"flac"` | `"flac"` or `"wav"`, 16-bit PCM |

### [vad]

Energy + spectral-flatness detector with hysteresis. Defaults are
design values for clean recordings; tune per corpus and record them in
the datasheet.

| Key | Type | Default | Notes |
|---|---|---|---|
| `frame_ms` | float | 20.0 | analysis frame length |
| `hop_ms` | float | 10.0 | frame hop; must not exceed `frame_ms` |
| `onset_db` | float | -40.0 | dBFS RMS level where speech may start |
| `offset_db` | float | -50.0 | dBFS RMS level where speech may end (hysteresis) |
| `flatness_max` | float | 0.4 | spectral-flatness veto for onset; broadband noise measures above 0.45 |
| `min_speech_ms` | float | 250.0 | shorter intervals are dropped |
| `min_silence_ms` | float | 200.0 | silence must last this long to close an interval |
| `padding_ms` | float | 50.0 | padding on both sides, clamped to the recording |

### [segment]

| Key | Type | Default | Notes |
|---|---|---|---|
| `min_duration_s` | float | 1.0 | shorter segments are dropped |
| `noise_context_s` | float | 0.3 | silence kept around each segment; SNR also uses the original recording's noise floor (stored as `noise_floor_db`); 0 disables the context |
| `noise_context_s` | float | 0.3 | silence kept around each segment so the SNR estimate reads the noise floor; 0 disables |

### [quality]

| Key | Type | Default | Notes |
|---|---|---|---|
| `min_duration_s` | float | 1.0 | |
| `max_duration_s` | float | 30.0 | |
| `max_clipping_ratio` | float | 0.01 | fraction of samples at or beyond +/-0.999 |
| `min_snr_db` | float | 15.0 | p90/p10 frame-power estimate; assumes ~10% non-speech frames |
| `min_loudness_lufs` | float | -35.0 | ungated BS.1770 approximation |
| `max_loudness_lufs` | float | -10.0 | |
| `max_silence_ratio` | float | 0.5 | fraction of samples below -50 dBFS |
| `min_speech_rate` | float | 2.0 | normalized characters per second |
| `max_speech_rate` | float | 30.0 | catches text far longer than the audio |
| `sample_rate` | integer or absent | absent | required rate when set; absent accepts any |

### [split]

| Key | Type | Default | Notes |
|---|---|---|---|
| `train` | float | 0.9 | train fraction |
| `dev` | float | 0.05 | dev fraction; test gets the remainder |

Splits hash the speaker ID (SHA-256, first 64 bits), so they are
deterministic and speaker-disjoint.

## Manifest schema

JSONL, one object per line; audio paths are relative to the manifest's
directory. Duplicate ids and schema violations are errors.

| Field | Type | Notes |
|---|---|---|
| `id` | string | unique; also the shard sample key (no dots) |
| `audio_path` | string | relative to the manifest directory |
| `text` | string | raw transcript; may be empty |
| `normalized_text` | string | spoken form; empty until the filter sets it |
| `speaker_id` | string | split key |
| `language` | string | BCP 47 tag |
| `duration_s` | float | seconds |
| `sample_rate` | integer | Hz |
| `source` | string | dataset or recording source |
| `license` | string | audio license |
| `quality` | object or null | `clipping_ratio`, `snr_db`, `loudness_lufs` (null for silence), `silence_ratio`, `speech_rate` |
| `split` | string or null | `train`, `dev`, `test`, or null |

`rejected.jsonl` rows carry `id`, `audio_path`, and `reasons` (list of
codes). Reason codes: `duration`, `sample_rate`, `clipping`, `snr`,
`loudness`, `silence`, `speech_rate`, `channels`.

## Shard format

WebDataset-compatible tar shards, written with stdlib `tarfile`
(deterministic: sorted keys, fixed member order, mtime 0). Members per
sample: `{key}.flac` or `{key}.wav` (16-bit PCM), `{key}.json` (the
manifest record), optional `{key}.phonemes.txt` (space-separated IPA
from the text frontend, when the language has a pack). Keys contain no
dots or path separators.

`index.json` fields: `shards` (list of `name`, `sha256`, `num_samples`,
`size_bytes`), `num_samples`, `total_bytes`, `manifest_sha256`,
`fingerprint` (manifest, per-sample audio content hashes, and shard
settings). `multivoice_data.verify_shards(index_path)` re-checks every
checksum. `write_shards` consumes samples sorted by unique key as an
iterable (one sample in memory at a time) and publishes the finished set
as a complete replacement, removing only obsolete shards it created.

## Optional extras and licenses

The core runs on CPU with numpy (BSD-3-Clause), soundfile
(BSD-3-Clause), and the Apache-2.0 workspace packages; shards use the
standard library, not the `webdataset` package.

| Extra | Dependencies | Licenses | Enables |
|---|---|---|---|
| `vad` | onnxruntime | MIT | `SileroVad` adapter for the Silero VAD v5 ONNX model (MIT); the model file is supplied by the caller, never downloaded |
| `align` | torch, torchaudio | BSD-3-Clause, BSD-2-Clause | `CtcForcedAligner` around `torchaudio.functional.forced_align`; the caller supplies the CTC emission model |

MMS-FA alignment weights are CC-BY-NC-4.0 and never enter released
weights, training data, or distillation targets
([ADR 0014](../adr/0014-licensing-gate.md)); permissive Tajik alignment
weights are to be evaluated. Third-party components are tracked in
[third-party models](../legal/third-party-models.md).

## Python API

The package exposes the same steps as functions: `segment`, `evaluate`,
`prepare_audio`, `write_shards`, `read_shard`, `verify_shards`,
`generate_datasheet`, `read_manifest`, `write_manifest`,
`split_by_speaker`, and the `Aligner`/`VoiceActivityDetector` protocols
with their implementations. Docstrings are Google-style and rendered
by mkdocstrings.
