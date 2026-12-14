# ADR 0002: Hybrid model family (flow + speech LM)

- **Status:** accepted — amended by
  [ADR 0010](0010-adapt-permissive-bases.md) (Phase 1 adapts permissive
  bases in one pilot; no from-scratch training)
- **Date:** 2026-12-14
- **Decision-makers:** @jaloliddinsb-a11y (Lead Maintainer)
- **Consulted:** architecture brief second-opinion review
- **Informed:** all contributors

## Context and problem statement

MultiVoice must serve two very different workloads: cheap, low-latency
streaming synthesis for free and individual users, and premium
expressiveness with high-similarity voice cloning for professional
users. One architecture serves both poorly: non-autoregressive models
are fast but less expressive; autoregressive speech LMs are expressive
but cost latency and GPU time. We must choose the model family split
before training starts, because it determines data, recipes, and
serving infrastructure.

## Decision drivers

- First-audio latency target < 300 ms on L4/A10-class GPUs for the
  default path (target, to be confirmed by benchmark).
- Premium expressiveness and cloning quality must be reachable without
  redesigning the stack.
- Colab-scale compute: training and serving budgets must stay modest.
- Shared improvements: frontend, vocoder, and speaker encoder work
  should benefit every voice.
- Licensing: every initialization checkpoint must clear the gate.

## Considered options

1. Flow-matching family only (`multivoice-flow`).
2. Speech-LM family only (`multivoice-lm`).
3. Hybrid: both families sharing frontend, vocoder, speaker encoder.

## Decision outcome

Chosen option: **hybrid**. `multivoice-flow` (non-autoregressive
rectified-flow DiT, explicit durations, distilled to 4–8 NFE, chunked
streaming) is the default for Free/Pro and ships in Phase 1.
`multivoice-lm` (0.5B speech LM + token-to-mel flow decoder + shared
vocoder) is the premium "HD voice" path for Business, Phase 2. Both
consume the same phoneme stream and share the vocoder, speaker
encoder, and watermark. See [models](../explanation/models.md).

### Consequences

- Good: each workload gets an architecture suited to it; the shared
  layers compound improvements.
- Good: the Business plan does not depend on an unverified checkpoint
  (fallback: LM from Qwen2.5-0.5B on own speech tokens).
- Bad: two training and serving stacks to maintain; mitigated by
  sharing everything except the acoustic layer.
- Bad: eval must compare families (CMOS) as well as gate each one.

### Confirmation

Model releases carry per-family eval results in their model cards;
the release workflow runs the eval gate per family. Architecture
changes to either family require an RFC.

## Pros and cons of the options

### Flow-matching family only

- Good: one stack; cheapest serving; streaming is natural.
- Bad: expressiveness ceiling; premium cloning quality would require
  a later redesign.

### Speech-LM family only

- Good: best expressiveness and cloning; one stack.
- Bad: autoregressive latency and cost make a free tier and
  interactive use impractical at our compute scale.

### Hybrid with shared components

- Good: latency and quality goals both reachable; shared data and
  components; phased delivery (flow first).
- Bad: more surface area; two export/serving paths (ONNX/TensorRT vs
  continuous batching).

## More information

- [Models explanation](../explanation/models.md)
- [Evaluation reference](../reference/evaluation.md)
- [ADR 0004](0004-train-on-colab-with-portable-recipes.md) — compute
  constraints that shaped the split.
- Revisit if measured CMOS shows no premium advantage for the LM
  family, or if flow distillation closes the expressiveness gap.
