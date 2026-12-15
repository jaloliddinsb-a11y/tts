---
title: Prepare a dataset
description: Run the multivoice-data pipeline on recordings - config, commands, outputs, datasheet, and license checks before training.
---

# Prepare a dataset

This guide shows how to turn raw speech recordings — pilot-voice
sessions or a permissively licensed corpus — into sharded training data
with the `multivoice-data` package. The reasoning behind the pipeline
is in [data strategy](../explanation/data-strategy.md); every key and
default is in the [data pipeline reference](../reference/data-pipeline.md).

## Before you start

- Install the workspace: `uv sync --all-packages`.
- Check the source license **before** processing: every corpus must be
  listed in [data sources](../data/sources.md) with a verified license,
  and every recorded voice needs a signed release form
  ([licensing gate](../adr/0014-licensing-gate.md)). A license on labels
  is not a license on audio.
- Collect the recordings as WAV or FLAC files in one directory, with a
  transcript for each recording.

## Prepare the inputs

Create a transcripts TSV with three tab-separated columns and no
header: audio filename (relative to the recordings directory), speaker
ID, and raw text. Lines starting with `#` are comments. Shown with
`<TAB>` markers; replace each marker with one real tab character
(U+0009) in the file.

```text
session-001.wav<TAB>pilot-a<TAB>Салом, ин санҷиши сифати садо аст.
session-002.wav<TAB>pilot-a<TAB>Имрӯз ҳаво хуб аст.
```

One recording may contain one utterance (a corpus clip) or several
(a long session). When a recording yields several segments, the
segments are written without text: per-segment transcripts require ASR
re-transcription, which is planned (Phase 1) and not part of this
package yet. Untexted segments are rejected by the quality filter until
a transcript is attached.

Write a pipeline config next to the inputs (TOML; relative paths
resolve against the config file):

```toml
[input]
recordings_dir = "recordings"
transcripts = "transcripts.tsv"
language = "tg"
source = "example-source"            # fictional; replace with your source name
license = "REPLACE-WITH-VERIFIED-LICENSE"

[output]
work_dir = "work"
sample_rate = 24000
target_lufs = -16.0
shard_mb = 256.0
audio_format = "flac"

[vad]
onset_db = -40.0
offset_db = -50.0

[quality]
min_snr_db = 15.0
min_duration_s = 1.0

[segment]
min_duration_s = 1.0
max_duration_s = 15.0
noise_context_s = 0.3

[split]
train = 0.9
dev = 0.05
```

`example-source` and `REPLACE-WITH-VERIFIED-LICENSE` are placeholders, not
a real corpus or license. Set `source` and `license` to the values
verified in [data sources](../data/sources.md) before processing; they
travel with every utterance into the shards and the datasheet.

## Run the pipeline

Run every step in order:

```bash
uv run multivoice-data run --config pipeline.toml
```

Or run the steps one at a time:

```bash
uv run multivoice-data segment --config pipeline.toml
uv run multivoice-data filter --config pipeline.toml
uv run multivoice-data shard --config pipeline.toml
uv run multivoice-data datasheet --config pipeline.toml
```

Re-runs are idempotent: audio steps skip items whose content hash and
parameters are already in `work/cache.json`, and a cached item is reused
only while its output files still match their recorded hashes, so an
overwritten or corrupted file is rebuilt automatically. Sharding is
skipped when the shard index fingerprint (manifest, audio content hashes,
and shard settings) is unchanged and all checksums verify; a rebuild
publishes a complete replacement shard set and removes obsolete shards it
created earlier, including archives written under a different shard
prefix. Segmentation cache entries carry a schema version, so entries
written by an older release are recomputed instead of reused, and a
cached shard set is trusted (and cleaned up) only if its index lists
exactly the accepted samples; otherwise the shards are rebuilt. Deleting `work/cache.json` alone re-runs `segment` and
`filter` but leaves up-to-date shards in place; to force a full rebuild,
delete the `work/` directory. Errors exit with code 1 and a message on
stderr.

## Read the outputs

Everything lands under `work/`:

```text
work/
  segments.jsonl      # segmented utterances (manifest)
  segments/           # segmented WAV files
  accepted.jsonl      # utterances that passed the quality filter
  rejected.jsonl      # dropped utterances with reason codes
  normalized/         # resampled, loudness-normalized WAV files
  shards/             # WebDataset tar shards + index.json (sha256)
  datasheet.md        # generated datasheet
  cache.json          # content-hash cache for idempotent re-runs
```

Point the training code at `work/shards/`; `index.json` lists every
shard with its checksum and sample count. Verify a shard directory at
any time from Python:

```python
from pathlib import Path

from multivoice_data import verify_shards

verify_shards(Path("work/shards/index.json"))
```

## Read the datasheet

`work/datasheet.md` follows the
[datasheet template](../data/datasheet-template.md). Computed sections
(hours per speaker, split, and source; duration histogram; license
table; rejection counts; text statistics) are measured from the
manifest. Sections marked **"To be completed by the dataset
maintainer"** — motivation, consent process, maintenance — must be
answered by a human before the dataset is used. Copy the finished
datasheet to `docs/data/datasheet-<name>.md` and link it from the
source's row in [data sources](../data/sources.md).

## Check licenses before training

Before `multivoice-flow` trains on the shards:

1. Every source row in [data sources](../data/sources.md) is
   **verified**, and the license allows the intended release
   ([ADR 0014](../adr/0014-licensing-gate.md)).
2. The datasheet is complete, including consent for every voice.
3. Any third-party component used in cleaning (VAD models, aligners)
   is recorded in [third-party models](../legal/third-party-models.md).
   The optional Silero VAD adapter needs the `vad` extra and a
   caller-supplied model file; MMS-FA alignment weights are CC-BY-NC
   and never enter released artifacts.
4. Evaluation data stays separate: FLEURS `tg_tj` is evaluation only
   ([ADR 0011](../adr/0011-tajik-asr-and-evaluation.md)).
