# ADR 0009: Publish weights on Hugging Face Hub

- **Status:** accepted
- **Date:** 2026-12-14
- **Decision-makers:** @jaloliddinsb-a11y (Lead Maintainer)
- **Consulted:** owner decision
- **Informed:** all contributors

## Context and problem statement

Released weights need a distribution channel the community already
uses, with versioning, gating for cloning-capable models, model cards,
and a demo. GitHub releases alone lack gating, model metadata, and
discovery; a self-hosted download server adds ops burden. The owner
chose Hugging Face Hub under an organization (name to be confirmed;
docs use `multivoice` as the only placeholder).

## Decision drivers

- Community reach: Hub is where TTS users look for models.
- Gating: cloning-capable weights must require acceptance of the
  consent policy and model license.
- Versioning: one version string across Git tag, GitHub release,
  CHANGELOG, and Hub revision.
- Safety: eval gate before upload; protected release environment.
- Format: safetensors + config + model card with HF YAML metadata.

## Considered options

1. GitHub releases only.
2. Hugging Face Hub as the primary channel, Git tags as the source of
   truth for versions.
3. Self-hosted model download server.

## Decision outcome

Chosen option: **Hugging Face Hub primary**. Repos:
`multivoice/multivoice-flow-tg`, `multivoice/multivoice-lm-tg`,
`multivoice/multivoice-vocoder`, dataset
`multivoice/multivoice-golden-testset-tg`, Space
`multivoice/multivoice-demo` (Gradio, ZeroGPU). Cloning-capable models
are gated (manual or auto-approve with recorded acceptance). Release
automation: GitHub Actions on `model-v*` tag or manual dispatch →
eval gate → upload via `huggingface_hub` (`HF_TOKEN` in Secrets,
protected environment with required reviewer) → Hub revision/tag
matching the Git tag. README links to Hub appear only after repos
exist. See [release guide](../how-to/release-to-hugging-face.md).

### Consequences

- Good: discovery, gating, model-card metadata, and a demo come with
  the platform.
- Good: one version string everywhere; releases are reproducible from
  the tag.
- Bad: platform dependency (terms, availability); mitigated by Git
  tags and the open repo remaining the source of truth.
- Bad: org name is a placeholder until the owner creates it; docs must
  not invent alternatives.

### Confirmation

The release workflow fails closed on eval-gate failure; environment
protection requires a human reviewer before upload. Post-release
checklist verifies version-string consistency and that README links
resolve.

## Pros and cons of the options

### GitHub releases only

- Good: everything in one place; no external platform.
- Bad: no gating, no model metadata/discovery, large-file friction.

### Hugging Face Hub primary

- Good: gating, metadata, community reach, Spaces demo; automation
  keeps versions consistent.
- Bad: platform dependency; token and environment management.

### Self-hosted downloads

- Good: full control.
- Bad: ops burden, no discovery, gating and cards rebuilt from
  scratch.

## More information

- [Release to Hugging Face](../how-to/release-to-hugging-face.md)
- [ADR 0008](0008-safetensors-only-checkpoints.md) — release format.
- [ADR 0005](0005-open-model-closed-service.md) — licensing split.
- Revisit if Hub terms change incompatibly with the model license.
