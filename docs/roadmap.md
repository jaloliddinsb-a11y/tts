---
title: Roadmap
description: MultiVoice phases 0-3 with deliverables and exit criteria.
---

# Roadmap

MultiVoice ships in phases. Each phase has explicit exit criteria; a
phase does not end until its criteria are met. Dates are not promised.
The hosted MultiVoice Cloud follows the same phases; only its public
surface (REST API, MCP endpoint) is described here.

## Phase 0 — architecture and skeleton (current)

Deliverables:

- Architecture documentation, ADRs, and this documentation set.
- Community and governance files: contributing guide, code of conduct,
  security policy, responsible AI policy, model license draft.
- RFC process and issue forms.

Exit criteria:

- Documentation set merged and building without warnings.
- ADRs recorded for the model family, frontend approach, training
  platform, licensing split, watermarking, consent, checkpoint format,
  and weight publication.
- Model license draft reviewed by legal counsel before any weights
  release (carried into Phase 1).

## Phase 1 — MVP

Deliverables:

- `multivoice-text`: Tajik text frontend (normalization, rules + lexicon
  G2P, stress, SSML subset), with exhaustive normalization tests.
- `multivoice-flow` trained and released with two preset voices;
  vocoder trained; AudioSeal watermark on every output.
- Voice-cloning beta with the full consent lifecycle (liveness phrase,
  speaker match, moderation, revocation).
- Data foundation verified: every source in
  [data sources](data/sources.md) checked for hours and license; a
  pilot voice (one speaker, 10–20 hours, estimate) recorded and
  quality-measured before the full studio set is ordered.
- Resumable Colab training recipes and thin notebooks (`00`–`07`),
  portable to rented GPUs.
- Evaluation suite and the Tajik golden test set; human MOS with native
  raters as the release gate.
- `multivoice-server` (inference), `multivoice-sdk` (Python),
  `multivoice-mcp` (local stdio MCP server talking to the cloud API).
- MultiVoice Cloud launches with the public REST API
  (`/api/v1`) and Free/Pro plans; audio quality tiers as documented in
  [audio quality](explanation/audio-quality.md).
- First weights published on Hugging Face Hub per
  [the release guide](how-to/release-to-hugging-face.md).

Exit criteria:

- Eval gate passed on the golden test set (initial targets in
  [evaluation](reference/evaluation.md)); native-rater MOS reported in
  the model card.
- Consent flow audited end to end, including revocation deletion within
  30 days.
- REST API v1 contract frozen and published as OpenAPI 3.1; SDK and
  local MCP server work against it.
- Latency targets confirmed by benchmark on the reference GPU (targets,
  not promises, until measured).
- Model license finalized; third-party provenance table fully verified
  for every component used.

## Phase 2 — premium quality and reach

Deliverables:

- `multivoice-lm` HD voices (expressiveness and premium cloning),
  released only after the licensing gate and eval gate pass.
- Remote MCP endpoint on MultiVoice Cloud
  (`https://voice.ebusinessglobe.com/mcp`).
- Audio render expansion: `binaural` and `surround_5_1` modes; 48 kHz
  bandwidth extension or a native 48 kHz vocoder.
- More preset voices from the full studio recording set (2–4 voices,
  20–40 hours each, estimate), with signed release forms.
- Expanded evaluation: 48 kHz quality tests (ViSQOL and listening),
  mono-compatibility checks for stereo renders.
- Business plan on MultiVoice Cloud with HD voices and higher audio
  quality tiers.

Exit criteria:

- HD voices pass the human eval gate and are measurably preferred over
  `multivoice-flow` on expressiveness tasks (CMOS protocol).
- Remote MCP passes the same authorization and abuse controls as the
  REST API.
- Every new voice has consent evidence and a published voice card.

## Phase 3 — edge and more languages

Deliverables:

- On-device/edge inference (exported ONNX/TensorRT paths, small
  footprints).
- First-order Ambisonics (AmbiX) rendering for VR/360 video.
- Additional language packs beyond Tajik, each through the
  [add-a-language process](how-to/add-a-language.md).
- Advanced SSML editing in the studio; more community voices.

Exit criteria:

- Each new language passes its own golden-test-set eval gate with
  native raters before release.
- Edge builds meet published size and RTF budgets on the reference
  devices (budgets fixed when the phase starts).

## Related decisions

- [ADR 0002: hybrid model family](adr/0002-hybrid-model-family.md)
- [ADR 0004: train on Colab with portable recipes](adr/0004-train-on-colab-with-portable-recipes.md)
- [ADR 0005: open model, closed service](adr/0005-open-model-closed-service.md)
