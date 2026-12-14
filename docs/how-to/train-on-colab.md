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

!!! note "Available in Phase 1"

    The packages and notebooks referenced here do not exist yet
    (Phase 0). Every command on this page is **planned (Phase 1)** and
    will run as written once the packages land. Nothing is runnable
    today.

## Before you start

- A Google account with **Colab Pro+** (or purchased compute units);
  the free tier is not sufficient for training runs.
- Google Drive space for checkpoints and dataset shards (or a GCS
  bucket).
- A fork of the repository and the dataset shards prepared by
  `01_data_prep` (see [data strategy](../explanation/data-strategy.md)).

The notebooks are thin; all logic lives in the packages and is tested
there ([code style](../contributing/code-style.md)):

| Notebook | Purpose |
|---|---|
| `00_setup` | Environment, GPU check, Drive mount |
| `01_data_prep` | Cleaning pipeline (Tajik ASR, never Whisper for Tajik) → WebDataset shards |
| `02_train_vocoder` | Vocoder training, then fine-tuning on mels from our own acoustic model |
| `03_train_flow` | `multivoice-flow` adaptation from the permissive base (pilot) |
| `04_distill_flow` | Guidance distillation, ZipVoice style (4–8 NFE target) |
| `05_finetune_lm` | `multivoice-lm` adaptation (pilot); post-training LoRA SFT → RAFT → optional DPO (Phase 2) |
| `06_eval` | Evaluation suite (independent Tajik ASR + ground-truth CER floor) |
| `07_export_onnx` | ONNX/TensorRT export |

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
uv sync
```

## Step 3: Cache shards to local disk

Never stream training shards from Drive — the I/O latency starves the
GPU. Copy them to the Colab local disk at session start:

```bash
mkdir -p /content/shards
cp -r "/content/drive/MyDrive/multivoice/shards/." /content/shards/
```

Point the training config at `/content/shards`. The copy is ephemeral;
the Drive copy is the source of truth.

## Step 4: Launch a resumable run

```bash
uv run python -m multivoice_models.train --config configs/flow_tg.yaml --resume auto
```

`--resume auto` finds the newest checkpoint in the configured
checkpoint directory and restores model, optimizer, EMA, RNG state,
and **data loader position**. On a fresh run it starts from the
configured base checkpoint; after a disconnect it continues exactly
where it stopped.

## Step 5: Checkpoint cadence

Checkpoints save every N minutes (config key
`train.checkpoint.every_minutes`, default 15) to Drive (or GCS), not to
the ephemeral disk:

```yaml
train:
  checkpoint:
    dir: /content/drive/MyDrive/multivoice/checkpoints/flow_tg
    every_minutes: 15
    keep_last: 3
```

Fifteen minutes is the default worst-case loss on a sudden disconnect;
lower it when compute units are expensive relative to your patience.
Checkpoints are safetensors
([ADR 0008](../adr/0008-safetensors-only-checkpoints.md)).

## Step 6: Survive session limits

- Sessions end at ≤ 24 h (often sooner). Treat every run as a sequence
  of sessions, not one long job.
- When the session dies: reconnect, re-run `00_setup`, re-cache shards
  (Step 3), re-launch with `--resume auto` (Step 4). No manual state
  surgery.
- Keep the browser tab open while training; Colab may reclaim idle
  interactive sessions. Do not rely on background execution.
- Before a planned stop, trigger a final checkpoint so nothing is lost.

## Step 7: Monitor

- TensorBoard logs go to the checkpoint directory; W&B is optional
  (`train.logger: wandb`).
- Watch loss curves, gradient norm, and validation samples; listen to
  periodic audio samples — metrics alone do not catch pronunciation
  regressions.
- Run `06_eval` at milestones; the eval gate, not the training loss,
  decides releases ([evaluation](../reference/evaluation.md)).

## Step 8: Control cost

- bf16, FlashAttention/SDPA, gradient checkpointing, and gradient
  accumulation are on by default; they cut memory and unit burn.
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
uv sync
uv run python -m multivoice_models.train --config configs/flow_tg.yaml --resume auto
```

Differences are environmental only: shards live on the instance disk
(no Drive copy step), checkpoints go to a persistent volume or object
storage, and sessions do not expire. Copy the latest checkpoint from
Drive to the instance before resuming, and copy new checkpoints back
afterwards if you intend to return to Colab.
