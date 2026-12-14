# ADR 0008: safetensors-only checkpoints

- **Status:** accepted
- **Date:** 2026-12-14
- **Decision-makers:** @jaloliddinsb-a11y (Lead Maintainer)
- **Consulted:** code style and security policy
- **Informed:** all contributors

## Context and problem statement

PyTorch's default pickle-based checkpoints (`.pt`, `.bin`) execute
arbitrary code on load. MultiVoice loads checkpoints from Drive,
community PRs, rented GPUs, and Hugging Face Hub — a wide trust
boundary. Checkpoint format is also a release-format decision: Hub
users and downstream tooling increasingly expect safetensors.

## Decision drivers

- Loading untrusted pickle files is remote code execution; the
  project cannot audit every checkpoint's provenance.
- Releases must be safe for the community to download and load.
- Resume must preserve full training state (optimizer, EMA, RNG,
  data loader), not just weights.
- Interoperability with Hub tooling and inference runtimes.

## Considered options

1. Pickle checkpoints (`.pt`/`.bin`), the PyTorch default.
2. safetensors only, for weights and training state.
3. Both formats, safetensors preferred.

## Decision outcome

Chosen option: **safetensors only**. All saved and loaded checkpoints
are safetensors; `torch.load` on untrusted files is prohibited by
[code style](../contributing/code-style.md). Training state beyond
tensors (optimizer structure, RNG state, data loader position) is
stored as tensors plus a JSON sidecar, so `--resume auto` restores
everything without pickle. Hub releases ship safetensors +
`config.json` + model card
([release guide](../how-to/release-to-hugging-face.md)).

### Consequences

- Good: loading a checkpoint cannot execute code; community PRs and
  Hub downloads are safe by construction.
- Good: format interoperability with Hub and inference runtimes.
- Bad: non-tensor state needs explicit serialization (JSON sidecar);
  slightly more code than `torch.save`.
- Bad: third-party pickle checkpoints must be converted in a sandbox
  before use, and only after the licensing gate.

### Confirmation

Code review and lint rules reject `torch.load`/pickle in package code;
the release workflow validates that the bundle contains only
safetensors and declared metadata.

## Pros and cons of the options

### Pickle checkpoints

- Good: zero friction with stock PyTorch examples.
- Bad: arbitrary code execution on load — unacceptable across our
  trust boundaries.

### safetensors only

- Good: safe loading, Hub-native, explicit state serialization.
- Bad: conversion step for legacy checkpoints; sidecar discipline.

### Both formats

- Good: compatibility with older tooling.
- Bad: the unsafe path stays available and gets used; dual-format
  releases double validation work.

## More information

- [Code style](../contributing/code-style.md) — checkpoint rule.
- [SECURITY.md](https://github.com/jaloliddinsb-a11y/tts/blob/main/SECURITY.md)
- [ADR 0009](0009-publish-weights-on-hugging-face-hub.md) — release
  format on the Hub.
- Revisit only if a required runtime cannot consume safetensors.
