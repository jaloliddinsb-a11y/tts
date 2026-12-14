---
title: Third-party models
description: Provenance and licensing gate for every third-party checkpoint and component MultiVoice considers or uses.
---

# Third-party models

**Licensing gate**: no checkpoint or pretrained component is used —
for initialization, fine-tuning, distillation, or shipping — until its
**code license**, **weights license**, and **training-data provenance**
are recorded here and reviewed by a maintainer
([ADR 0005](../adr/0005-open-model-closed-service.md),
[CONTRIBUTING.md](https://github.com/jaloliddinsb-a11y/tts/blob/main/CONTRIBUTING.md)).

Status values: **verified** (all three columns checked and signed
off), **to verify** (candidate; not usable yet), **rejected** (fails
the allowlist). Nothing is verified yet (Phase 0). License values
below are the best current knowledge; "to verify" means exactly that —
the gate re-checks every claim at time of use, because licenses change
between releases.

## Component table

| Component | Role in MultiVoice | Code license | Weights license | Data provenance | Status | Notes |
|---|---|---|---|---|---|---|
| k2-fsa OmniVoice | candidate initialization for `multivoice-lm` | Apache-2.0 | to verify | to verify | to verify | Released 2026-03-31; 600+ languages claimed; Tajik coverage and quality to verify before any use |
| Qwen2.5-0.5B | LM initialization for `multivoice-lm` (fallback: train on own speech tokens) | Apache-2.0 | Apache-2.0 | upstream pretraining corpora; review terms before use | to verify | The 0.5B size is Apache-2.0; larger Qwen sizes carry different licenses — re-check if the size changes |
| CosyVoice 2/3 family | candidate initialization for `multivoice-lm` | Apache-2.0 (code) | per checkpoint — to verify | to verify | to verify | Verify **each checkpoint** at time of use; code license does not imply weights license |
| F5-TTS (original checkpoints) | excluded | MIT (code) | CC-BY-NC | n/a | rejected | Original weights are NonCommercial; never used for commercial models. The architecture may be reimplemented under its code license |
| Vocos | vocoder reference implementation | MIT | MIT (reference weights) — to verify | reference weights trained on open speech corpora — to verify | to verify | Fine-tuned on Tajik + Persian regardless; reference weights only a starting point |
| BigVGAN | vocoder alternative | MIT | MIT — to verify | to verify | to verify | Kept as an alternative if Vocos-style quality falls short |
| AudioSeal | watermark on every output | MIT | MIT — to verify | to verify | to verify | Detector published alongside releases |
| WavLM | speaker similarity evaluation (WavLM-TDNN) | MIT | MIT — to verify | to verify | to verify | Evaluation only; not shipped in weights |
| ECAPA-TDNN / SpeechBrain | speaker encoder (cloning, eval, consent) | Apache-2.0 | per checkpoint — to verify | commonly VoxCeleb-derived; terms need review | to verify | VoxCeleb-derived checkpoints may carry research-only terms; verify before any commercial use |
| Whisper large-v3 | ASR for **data cleaning only** | MIT | MIT | weakly supervised web-scale audio (upstream) | to verify | Never the evaluation ASR (no circularity); not shipped |
| MMS | forced alignment for data cleaning (supports Tajik) | MIT (fairseq-based code) | CC-BY-NC-4.0 | religious-readings recordings; per-language terms | to verify | NC weights: internal data-preparation tool only; never shipped, never distilled into released weights; legal review of alignment-use clearance required before use |

## Rules

1. **Record before use.** A PR that introduces a component adds or
   updates its row with all three columns filled from primary sources
   (license files, model cards, papers) — not from memory or summaries.
2. **Weights ≠ code.** An Apache-2.0 repository can host NC weights.
   Check the weights license of the exact checkpoint revision used,
   and pin the revision.
3. **Provenance matters.** Training-data terms of upstream checkpoints
   can restrict downstream commercial use even when the weights
   license looks permissive; record what is known and flag gaps.
4. **NC/ND never ships.** Components with NC/ND weights may at most be
   internal tools after explicit legal review (as with MMS alignment);
   they never enter released weights or their training.
5. **Re-verify at release.** The release checklist re-reads every row
   used by the released model
   ([release guide](../how-to/release-to-hugging-face.md)).
6. **Fallbacks exist.** `multivoice-lm` does not depend on any
   unverified checkpoint: the fallback is training the LM from
   Qwen2.5-0.5B on our own speech tokens.

## Related pages

- [Data sources](../data/sources.md) — the same gate for datasets.
- [Models](../explanation/models.md) — where each component fits.
- [ADR 0005](../adr/0005-open-model-closed-service.md) — the licensing
  split this table enforces.
