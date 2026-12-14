---
title: Configuration
description: Planned training and inference configuration keys for MultiVoice - YAML format, types, and defaults.
---

# Configuration

MultiVoice training and inference are configured with YAML files
(Hydra-style composition: a base config plus overrides). This page
lists the planned keys, types, and defaults. Defaults are design
defaults, not tuned values; they change as measurements arrive.

!!! note "Available in Phase 1"

    The config schema ships with the packages in Phase 1. Keys below
    are the planned contract; the schema is validated at load time.

## Example config

```yaml
train:
  seed: 42
  precision: bf16
  batch_size: 8            # per device; lower on smaller GPUs
  grad_accum: 1
  lr: 0.0001
  ema_decay: 0.999
  gradient_checkpointing: true
  resume: auto
  logger: tensorboard
  checkpoint:
    dir: /content/drive/MyDrive/multivoice/checkpoints/flow_tg
    every_minutes: 15
    keep_last: 3

data:
  shards_dir: /content/shards
  num_workers: 4
  sample_rate: 24000

model:
  family: multivoice-flow
  language: tg

inference:
  device: cuda
  nfe: 8
  streaming: true
  cfg_text: 2.0
  cfg_speaker: 2.0

audio:
  sample_rate: 24000
  channels: 1
  spatial: mono
  format: wav
  bit_depth: 16
  loudness_lufs: -16
  true_peak_dbtp: -1.0
```

## Training keys

| Key | Type | Default | Notes |
|---|---|---|---|
| `train.seed` | integer | 42 | RNG state is checkpointed for exact resume |
| `train.precision` | enum `bf16`, `fp16`, `fp32` | `bf16` | bf16 on A100/L4 |
| `train.batch_size` | integer | 8 | per device; effective batch = batch_size × grad_accum × devices |
| `train.grad_accum` | integer | 1 | raise when lowering batch_size |
| `train.lr` | float | 0.0001 | per-stage schedules live in stage configs |
| `train.ema_decay` | float | 0.999 | EMA weights used for eval and release |
| `train.gradient_checkpointing` | boolean | true | memory/compute trade |
| `train.resume` | enum `auto`, `none`, or path | `auto` | `auto` restores newest checkpoint incl. data loader state |
| `train.logger` | enum `tensorboard`, `wandb`, `none` | `tensorboard` | W&B optional |
| `train.checkpoint.dir` | path | required | Drive/GCS/persistent volume, never ephemeral disk |
| `train.checkpoint.every_minutes` | integer | 15 | worst-case loss on sudden disconnect |
| `train.checkpoint.keep_last` | integer | 3 | older checkpoints pruned |

## Data keys

| Key | Type | Default | Notes |
|---|---|---|---|
| `data.shards_dir` | path | required | WebDataset shards; local disk on Colab |
| `data.num_workers` | integer | 4 | loader workers; state is checkpointable |
| `data.sample_rate` | integer | 24000 | base synthesis rate |

## Model keys

| Key | Type | Default | Notes |
|---|---|---|---|
| `model.family` | enum `multivoice-flow`, `multivoice-lm` | `multivoice-flow` | lm in Phase 2 |
| `model.language` | string (BCP 47) | `tg` | language token/embedding |
| `model.checkpoint` | path | none | safetensors only |

Architecture hyperparameters (DiT depth/width, token rate, mel bins)
live in per-family stage configs shipped with the package; they are
fixed at training time and recorded in the released `config.json`.

## Inference keys

| Key | Type | Default | Notes |
|---|---|---|---|
| `inference.device` | enum `cuda`, `cpu` | `cuda` | |
| `inference.nfe` | integer | 8 | flow steps; guidance-distilled target range 4–8 |
| `inference.streaming` | boolean | true | chunked sentence streaming |
| `inference.cfg_text` | float | 2.0 | classifier-free guidance on text |
| `inference.cfg_speaker` | float | 2.0 | guidance on speaker |

## Audio render keys

| Key | Type | Default | Notes |
|---|---|---|---|
| `audio.sample_rate` | enum 24000, 48000 | 24000 | 48000 via native 48 kHz path (preferred) or BWE fallback |
| `audio.channels` | enum 1, 2, 6 | 1 | must match `spatial` |
| `audio.spatial` | enum `mono`, `stereo`, `binaural`, `surround_5_1` | `mono` | binaural/5.1 in Phase 2 |
| `audio.format` | enum `wav`, `flac`, `mp3`, `opus`, `pcm16` | `wav` | |
| `audio.bit_depth` | enum 16, 24 | 16 | wav/flac/pcm16 |
| `audio.loudness_lufs` | float | -16 | EBU R128; -14 for social targets |
| `audio.true_peak_dbtp` | float | -1.0 | true-peak ceiling |

See [audio quality](../explanation/audio-quality.md) for the pipeline
these keys control.

## Evaluation keys

| Key | Type | Default | Notes |
|---|---|---|---|
| `eval.asr_model` | string | required | Tajik ASR (Vosk Tajik or omni-ctc-300m-tajik); never the cleaning ASR, never Whisper for Tajik |
| `eval.golden_set` | path | required | per-language golden test set |
| `eval.gate` | boolean | true | fail the run on gate failure |

Every reported CER ships with the ground-truth CER floor. Thresholds
and protocols: [evaluation](evaluation.md).
