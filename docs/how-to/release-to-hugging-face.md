---
title: Release to Hugging Face
description: Publish MultiVoice weights to Hugging Face Hub - repos, gating, model card metadata, safetensors, eval gate, and release automation.
---

# Release to Hugging Face

Released MultiVoice weights are published on Hugging Face Hub. This
guide is the release process; the decision record is
[ADR 0009](../adr/0009-publish-weights-on-hugging-face-hub.md).

!!! note "Available in Phase 1"

    The release workflow lands with the first model release in
    Phase 1. No Hub repositories exist yet; nothing below is live.

## Repositories

The Hub organization is `multivoice` — a placeholder name to be
confirmed and created by the owner; it is the only placeholder used in
these docs. Planned repositories:

| Repo | Type | Content |
|---|---|---|
| `multivoice/multivoice-flow-tg` | model | `multivoice-flow` Tajik weights |
| `multivoice/multivoice-lm-tg` | model | `multivoice-lm` Tajik weights (Phase 2) |
| `multivoice/multivoice-vocoder` | model | shared vocoder |
| `multivoice/multivoice-golden-testset-tg` | dataset | Tajik golden test set |
| `multivoice/multivoice-demo` | Space | Gradio demo (ZeroGPU) |

The GitHub README links to Hub repos **only after they exist** — no
dead links.

## Release prerequisites

All of these are hard gates:

1. **Eval gate passed** on the golden test set, including human MOS
   with native Tajik raters ([evaluation](../reference/evaluation.md)).
2. **Model card complete** (Mitchell et al. structure) with measured
   metrics, limitations, and ethical considerations — no "to be
   reported" fields at release time
   ([flow card](../model-cards/multivoice-flow.md)).
3. **License finalized**: the MultiVoice Model License out of draft,
   and every third-party component verified in
   [third-party models](../legal/third-party-models.md).
4. **Datasheets** for every training dataset
   ([sources](../data/sources.md)).
5. **safetensors only** — no pickle checkpoints anywhere in the
   release ([ADR 0008](../adr/0008-safetensors-only-checkpoints.md)).

## Versioning

Model releases use tags `model-vX.Y.Z`. The **same version string**
appears in the Git tag, the GitHub release, `CHANGELOG.md`, and the Hub
repo revision/tag. Breaking input-representation or public-API changes
bump the major version.

## Model card metadata

Each Hub model repo's README starts with HF YAML metadata. Example for
`multivoice-flow-tg`:

```yaml
---
language:
  - tg
pipeline_tag: text-to-speech
library_name: multivoice-models
license: other
license_name: multivoice-model-license
license_link: https://github.com/jaloliddinsb-a11y/tts/blob/main/MODEL_LICENSE.md
tags:
  - text-to-speech
  - tajik
  - flow-matching
  - multivoice
---
```

Add `datasets` (training datasets, listed at release) and `base_model`
when the model is adapted from another checkpoint (for example
`meituan-longcat/LongCat-AudioDiT-1B` for flow, or the pilot-winning LM
base). The repo also contains `config.json`, audio samples, and the
eval table.

## Gating

Models with zero-shot cloning are **gated**: access requires accepting
the consent policy and the MultiVoice Model License (manual approval,
or auto-approve with recorded acceptance). The vocoder and non-cloning
components may be ungated. Gating is configured in the Hub repo
settings and documented in the model card.

## Release automation

A GitHub Actions workflow (planned) runs on a `model-v*` tag or manual
dispatch:

1. Run the eval suite; **fail the release if the gate fails**.
2. Build the release bundle: safetensors weights, `config.json`, model
   card README, samples, eval table.
3. Upload via `huggingface_hub` using `HF_TOKEN` from GitHub Secrets.
   The job runs in a protected environment with a required reviewer.
4. Create a Hub revision/tag matching the Git tag.

Upload step (planned implementation shape):

```python
import os

from huggingface_hub import HfApi

api = HfApi(token=os.environ["HF_TOKEN"])
repo_id = "multivoice/multivoice-flow-tg"
api.create_repo(repo_id, repo_type="model", exist_ok=True)
api.upload_folder(folder_path="dist/model", repo_id=repo_id)
api.create_tag(repo_id, tag="model-v0.1.0")
```

The version in the example is illustrative; the workflow derives it
from the Git tag.

## Demo Space

`multivoice/multivoice-demo` is a Gradio Space on ZeroGPU: text input,
voice picker (presets only), language selector, and audio output. It
runs the released checkpoint, watermarks every output, and links to
the model card and license. Cloning is not exposed in the public demo.

## After the release

- Add the Hub links to the GitHub README (they exist now).
- Update the model card status from "not yet trained" to the measured
  release values, in the same PR as the release tag.
- Announce with the eval table and known limitations; never announce
  targets as results.
