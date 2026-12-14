# ADR 0004: Train on Colab with portable recipes

- **Status:** accepted
- **Date:** 2026-12-14
- **Decision-makers:** @jaloliddinsb-a11y (Lead Maintainer)
- **Consulted:** owner decision (Colab Pro+ / compute units)
- **Informed:** all contributors

## Context and problem statement

The project needs GPU training without a standing cluster budget. The
owner chose Google Colab (Pro+ / compute units) as the default
platform. Colab sessions are ephemeral (≤ 24 h, often shorter), GPUs
vary between sessions (A100 40/80 GB, L4), and local disk is wiped on
disconnect. Training must survive this, and a run that outgrows Colab
must move to rented GPUs without a rewrite.

## Decision drivers

- Owner decision: Colab is the default training platform.
- Sessions ≤ 24 h ⇒ everything resumable, including data loader state.
- No persistent local disk ⇒ checkpoints and shards live in Drive/GCS.
- Community reproducibility: contributors must be able to run the
  same recipes on their own Colab or rented GPU.
- Cost control: compute units are prepaid; idle burn is waste.

## Considered options

1. Rented GPUs only (RunPod/Lambda/Vast).
2. Colab-only recipes, optimized for Colab specifics.
3. Colab default, with portable resumable recipes that run unchanged
   on any rented GPU.

## Decision outcome

Chosen option: **Colab default with portable recipes**. Plain PyTorch
with `accelerate` (no framework lock-in), Hydra-style YAML configs,
bf16, FlashAttention/SDPA, gradient checkpointing, gradient
accumulation, EMA. Checkpoints every N minutes (default 15) to
Drive/GCS with deterministic data loader state and `--resume auto`.
Shards are cached to Colab local disk at session start, never streamed
from Drive. Notebooks (`00_setup` … `07_export_onnx`) are thin; logic
lives in tested packages. The same command runs on rented GPUs with
only environmental differences. See
[train on Colab](../how-to/train-on-colab.md).

### Consequences

- Good: zero standing infrastructure cost; anyone with Colab can
  reproduce training.
- Good: portability means no lock-in when a run exceeds Colab.
- Bad: session churn costs operator attention; mitigated by
  one-command resume.
- Bad: up to N minutes of progress lost on sudden disconnect; the
  cadence is configurable.

### Confirmation

Every notebook must run top-to-bottom on a fresh session and resume
with `--resume auto` (notebook rule in
[code style](../contributing/code-style.md)); CI tests resume logic
on CPU with tiny configs.

## Pros and cons of the options

### Rented GPUs only

- Good: persistent disks, long sessions, predictable hardware.
- Bad: standing cost against the owner's decision; higher barrier for
  community reproduction.

### Colab-only recipes

- Good: simplest code, tuned to one environment.
- Bad: lock-in; a run that outgrows Colab needs a rewrite.

### Colab default, portable recipes

- Good: owner's platform honored; resumability and portability are
  engineering properties, not platform hacks.
- Bad: discipline required — every stateful component must be
  checkpointable.

## More information

- [Train on Colab](../how-to/train-on-colab.md)
- [Configuration reference](../reference/configuration.md)
- Revisit if Colab policy changes make Pro+ impractical; the recipes
  already run elsewhere.
