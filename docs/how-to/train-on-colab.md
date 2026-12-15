---
title: Train on Colab
description: Step-by-step guide to resumable MultiVoice training on Google Colab Pro+, and running the same recipe on a rented GPU.
---

# Train on Colab

This guide walks through training MultiVoice models on Google Colab
(Pro+ / compute units), the project's default training platform
([ADR 0004](../adr/0004-train-on-colab-with-portable-recipes.md)).
Colab sessions end (≤ 24 h), so every recipe is resumable and the same
code runs unchanged on a rented GPU.

!!! note "Status"

    The flow **training skeleton** is runnable today: notebooks
    `00_setup`–`03_evaluate_and_export` and
    `python -m multivoice_models.training` train a compact model end to
    end (the `tiny` preset is a CPU smoke test, no quality claims).
    Phase 1 **adaptation from permissive bases**, the cleaning pipeline,
    vocoder training, distillation, LM fine-tuning, the eval gate, and
    ONNX export are still planned; commands for those stages are marked
    planned below.

## Before you start

- A Google account with **Colab Pro+** (or purchased compute units);
  the free tier is not sufficient for training runs.
- Google Drive space for checkpoints and dataset shards (or a GCS
  bucket).
- A fork of the repository and the dataset shards prepared by
  `01_prepare_data`, which runs the `multivoice-data` pipeline (see
  [prepare a dataset](prepare-a-dataset.md) and
  [data strategy](../explanation/data-strategy.md)).

The notebooks are thin; all logic lives in the packages and is tested
there ([code style](../contributing/code-style.md)):

| Notebook | Status | Purpose |
|---|---|---|
| `00_setup` | available | Install at one revision, GPU check, Drive mount |
| `01_prepare_data` | available | Run the `multivoice-data` pipeline, publish a verified shard snapshot |
| `02_train_flow` | available (skeleton) | Resumable `multivoice-flow` training (`tiny` smoke preset) |
| `03_evaluate_and_export` | available (skeleton) | Sample mels, debug audio, export safetensors |
| ASR re-transcription and forced alignment | planned (Phase 1) | Tajik ASR (never Whisper for Tajik) and alignment feeding the cleaning pipeline |
| Vocoder training | planned (Phase 1) | Vocoder, then fine-tuning on mels from our own acoustic model |
| Flow adaptation pilot | planned (Phase 1) | `multivoice-flow` adaptation from the permissive base |
| Guidance distillation | planned (Phase 1) | ZipVoice style (4–8 NFE target) |
| LM fine-tuning | planned (Phase 2) | `multivoice-lm` adaptation; LoRA SFT → RAFT → optional DPO |
| Evaluation suite | planned (Phase 1) | Independent Tajik ASR + ground-truth CER floor |
| ONNX/TensorRT export | planned (Phase 1) | Deployment export |

Phase 1 training is **adaptation, not from-scratch training**: both
families start from permissively licensed bases that cleared the
[licensing gate](../legal/third-party-models.md) and are adapted on the
same 10–20 h Tajik pilot set
([ADR 0010](../adr/0010-adapt-permissive-bases.md)).

## Step 1: Select the GPU runtime

In Colab: **Runtime → Change runtime type → GPU**. Prefer A100
(40/80 GB) when available; L4 works for smaller stages and inference
checks. Check what you got before launching a long run:

```python
import torch

print(torch.cuda.get_device_name(0))
print(torch.cuda.get_device_properties(0).total_memory / 1e9, "GB")
```

If the session lands on a smaller GPU than the config assumes, lower
the per-device batch size and raise gradient accumulation — the
effective batch stays the same (see
[configuration](../reference/configuration.md)).

## Step 2: Mount Drive and install

```python
from google.colab import drive

drive.mount("/content/drive")
```

```bash
git clone https://github.com/jaloliddinsb-a11y/tts.git
cd tts
uv sync --all-packages --extra train
```

The `train` extra pulls torch, safetensors, soundfile, and the
workspace packages the trainer reads data with (`multivoice-text`,
`multivoice-data`).

On Colab the notebooks install the packages with pip instead. Every
notebook has one parameter cell, `REPO_REF`, and installs all four
packages from that revision, with the extra in the requirement name (the
extra must not sit inside the URL fragment, where pip ignores it):

```python
REPO_REF = "main"  # replace with a full commit SHA for a reproducible run
%pip install --quiet "multivoice-models[train] @ git+https://github.com/jaloliddinsb-a11y/tts.git@{REPO_REF}#subdirectory=packages/multivoice-models"
```

`main` moves between sessions. **For a reproducible run, replace
`REPO_REF` with the full SHA of the commit you trained with, in every
notebook.** The cell after the install prints the commit pip actually
installed for each package and fails if they differ; record that SHA with
the run. The trainer command is identical to the local one.

## Step 3: Cache shards to local disk

Never stream training shards from Drive — the I/O latency starves the
GPU. Copy the snapshot published by `01_prepare_data` to the Colab local
disk at session start. Copy through the index, not the folder: the
pipeline's `index.json` is the commit point and lists exactly the
archives of the dataset, and anything else in the folder (older
publications, unrelated archives) must not reach training.

```python
from pathlib import Path

from multivoice_models.training.shards import copy_snapshot

copy_snapshot(
    Path("/content/drive/MyDrive/multivoice/shards/flow_tg"),
    Path("/content/shards/flow_tg"),
)
```

`copy_snapshot` verifies the source against the recorded sizes and
sha256 checksums, copies only the index and the archives it lists,
verifies the copy, and replaces the destination as a whole. It stages
in a uniquely named sibling directory, refuses overlapping source and
destination trees, parks the replaced generation at `<dest>.old`, and
never deletes a directory it did not create. If a disconnect hits
between the two renames, the next call restores the old generation
first (`recover_snapshot` does the same on its own); a foreign
`<dest>.old` is reported, not removed. The copy is ephemeral; the Drive
snapshot is the source of truth.

### How the trainer reads shards

- **The index decides.** A directory with `index.json` is read through
  it: the listed archives, in index order, after size and sha256
  verification. A malformed index, a missing or modified archive, or a
  sample count that differs from the index is an error; the reader never
  falls back to globbing. A directory without an index is rejected
  unless the legacy mode is requested explicitly (simple test shards; a
  warning is logged).
- **Splits.** Training reads the `train` split and evaluation reads
  `dev`. `test` is never loaded, and records without a `split` are
  refused unless the legacy flag allows them (with a warning).
- **Text.** The training text is `normalized_text` (else `text`),
  phonemized with the same frontend as inference, so word boundaries
  (`<space>`) match. The `{key}.phonemes.txt` sidecar is accepted but
  not used, because it flattens words.
- **Speakers.** `speaker_id` is kept (legacy `speaker` is still read).
- **Hostile archives.** Members must be flat `{key}.flac|wav|json|phonemes.txt`
  regular files; nested or hidden names, links, duplicate members, a
  sample with two audio formats, and oversize members are rejected, and
  extraction never follows symlinks in the cache.
- **Identity.** Every loaded dataset has a `fingerprint`: an ordered
  digest of the selected records (key, split, speaker, text, token ids,
  and the sha256 of each audio file). For indexed archives it is also
  seeded with the producer fingerprint, the verified sha256 of every
  listed archive, and the selected splits. Equal lengths with different
  text or audio give different fingerprints.

Point `data.train` (and `data.dev`) at the snapshot directory, for
example `/content/shards/flow_tg`.

## Step 4: Launch a resumable run

```bash
uv run python -m multivoice_models.training --config flow_tg.toml --resume auto
```

`--resume auto` finds the newest checkpoint in the configured
checkpoint directory and restores model, optimizer, EMA, RNG state,
and **data position** (epoch, batch cursor, sampler seed). On a fresh
run it starts from scratch; after a disconnect it continues where it
stopped. `--resume <path>` resumes from a specific `step-XXXXXXXX`
directory. Initializing from a permissive base checkpoint is planned
(Phase 1 pilot).

The config is TOML. A minimal smoke run (the `tiny` preset is for smoke
tests only, no quality claims):

```toml
seed = 42
device = "auto"

[model]
preset = "tiny"

[data]
train = "/content/shards/flow_tg"
cache_dir = "/content/shard-cache"
batch_size = 4

[optim]
max_steps = 200
lr = 0.0001
warmup_steps = 20

[checkpoint]
dir = "/content/drive/MyDrive/multivoice/checkpoints/flow_tg"
every_steps = 50
keep_last = 3
```

`[model]` accepts `preset = "tiny"` or `"base"` plus any `FlowConfig`
field override; `[optim]` also takes `min_lr_ratio`, `weight_decay`,
`beta1`, `beta2`, `grad_accum`, and `clip_grad`. Training precision
follows `model.precision` (bf16 on CUDA when supported, fp16 +
GradScaler fallback, fp32 on CPU).

## Step 5: Checkpoint cadence

The skeleton checkpoints every N optimizer steps (config key
`checkpoint.every_steps`) to Drive (or GCS), not to the ephemeral disk,
and also on SIGTERM or Ctrl-C. It keeps the last `checkpoint.keep_last`
checkpoints plus the best-eval one. Writes are atomic (temp directory +
rename), so a kill mid-save never corrupts the previous checkpoint.
Checkpoints are safetensors plus a JSON sidecar
([ADR 0008](../adr/0008-safetensors-only-checkpoints.md)); optimizer
moment tensors live inside the training checkpoint only, and releases
export weights alone.

A time-based cadence (`every_minutes`, default 15, per
[ADR 0004](../adr/0004-train-on-colab-with-portable-recipes.md)) is
planned; until then, size `every_steps` so the worst-case loss on a
sudden disconnect is acceptable for your compute budget.

## Step 6: Survive session limits

- Sessions end at ≤ 24 h (often sooner). Treat every run as a sequence
  of sessions, not one long job.
- When the session dies: reconnect, re-run `00_setup` with the same
  `REPO_REF`, re-cache shards (Step 3), re-launch with `--resume auto`
  (Step 4). No manual state
  surgery.
- Keep the browser tab open while training; Colab may reclaim idle
  interactive sessions. Do not rely on background execution.
- Before a planned stop, trigger a final checkpoint so nothing is lost.

## Step 7: Monitor

- Metrics go to stdout and `metrics.jsonl` in the checkpoint directory
  (step, loss, learning rate, gradient norm, eval loss). Set
  `tensorboard = true` to also write TensorBoard event files there when
  tensorboard is installed; W&B is planned.
- With a dev set (`data.dev`), the eval loop logs dev loss and saves
  sample mels as PNG when matplotlib is installed. Watch loss curves
  and samples; listen to periodic audio — metrics alone do not catch
  pronunciation regressions.
- The release eval gate (independent Tajik ASR + CER floor + native
  MOS), not the training loss, decides releases
  ([evaluation](../reference/evaluation.md)); it is planned (Phase 1).

## Step 8: Control cost

- bf16 autocast, SDPA attention, and gradient accumulation cut memory
  and unit burn; gradient checkpointing is planned.
- Match the stage to the GPU: distillation and eval fit L4; large
  training runs want A100.
- Stop sessions when you are done — idle Pro+ sessions still consume
  your allowance.
- Track GPU-hours per stage; the recipes document rough budgets as
  estimates with assumptions, and you should record actuals.

## Running the same recipe on a rented GPU

When a run exceeds Colab practicality (RunPod, Lambda, Vast, or
similar), the recipe is unchanged:

```bash
git clone https://github.com/jaloliddinsb-a11y/tts.git
cd tts
uv sync --all-packages --extra train
uv run python -m multivoice_models.training --config flow_tg.toml --resume auto
```

Differences are environmental only: shards live on the instance disk
(no Drive copy step), checkpoints go to a persistent volume or object
storage, and sessions do not expire. Copy the latest checkpoint from
Drive to the instance before resuming, and copy new checkpoints back
afterwards if you intend to return to Colab.
