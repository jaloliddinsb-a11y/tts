# ADR 0010: Adapt permissive bases, not from-scratch training

- **Status:** accepted (amends
  [ADR 0002](0002-hybrid-model-family.md))
- **Date:** 2026-12-14
- **Decision-makers:** @jaloliddinsb-a11y (Lead Maintainer)
- **Consulted:** SOTA research review
  ([public summary](../explanation/research-basis.md))
- **Informed:** all contributors

## Context and problem statement

Phase 1 has Colab-scale compute and a small Tajik set: the pilot voice
of 10–20 hours (estimate). Training either model family from scratch on
that data cannot reach the quality bar, and none of the candidate open
bases supports Tajik. Whether Tajik transfers from a permissively
licensed base at all is the project's central unknown.
[ADR 0002](0002-hybrid-model-family.md) fixed the hybrid family split
and assumed a from-scratch flow model plus an LM initialized from a
small text LLM (Qwen2.5-0.5B). The
[SOTA research review](../explanation/research-basis.md) changes
how the families are built, not the split.

## Decision drivers

- Colab-scale compute: adaptation fits the Phase 1 budget; from-scratch
  training does not.
- Licensing: every base must clear the
  [licensing gate](0014-licensing-gate.md) before use.
- Measurement over reputation: candidates are picked by pilot
  measurement on the same data, not by published averages.
- Honesty: no candidate base supports Tajik; transfer quality is
  unproven and must be stated plainly.
- Few-step serving: the flow family must reach 4–8 NFE for the latency
  target.

## Considered options

1. Train both families from scratch in Phase 1 (the original
   [ADR 0002](0002-hybrid-model-family.md) plan).
2. Adapt permissively licensed bases in one pilot; defer from-scratch
   training to Phase 2 research.
3. Adapt only the LM family; keep the flow family from scratch.

## Decision outcome

Chosen option: **adapt permissive bases in one pilot**. The hybrid
family split stays (`multivoice-flow`, `multivoice-lm`). Neither family
is trained from scratch in Phase 1. Both are adapted from permissively
licensed bases in one pilot on the same 10–20 h Tajik set, and the
winning candidate per family is picked by measurement (independent-ASR
CER with the ground-truth floor, native-rater MOS/CMOS;
[ADR 0011](0011-tajik-asr-and-evaluation.md)). `multivoice-flow` ships
in Phase 1; the `multivoice-lm` premium path follows in Phase 2.

Pilot candidates (licenses read from the model-card bodies; every row
is re-verified at time of use per
[ADR 0014](0014-licensing-gate.md)):

| Family | Candidate base | Weights license |
|---|---|---|
| `multivoice-lm` | [FunAudioLLM/Fun-CosyVoice3-0.5B-2512](https://huggingface.co/FunAudioLLM/Fun-CosyVoice3-0.5B-2512) | Apache-2.0 |
| `multivoice-lm` | [Qwen/Qwen3-TTS-12Hz-0.6B-Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base) | Apache-2.0 |
| `multivoice-flow` | [meituan-longcat/LongCat-AudioDiT-1B](https://huggingface.co/meituan-longcat/LongCat-AudioDiT-1B) | MIT |

**None of these bases supports Tajik.** Transfer to Tajik is the
project's central unknown; the pilot exists to measure it, and no doc
may present transfer quality as established before it is measured.

Published precedents by others support the pilot's shape (not its
Tajik outcome):

- **Irish on Qwen3-TTS** ([arXiv 2610.38384](https://arxiv.org/abs/2610.38384)):
  12.8 h of Common Voice Irish took CER from 0.437 (zero-shot) to
  0.225 (fine-tuned) to 0.159 after one round of rejection
  fine-tuning — beating a tuned from-scratch system (0.397).
- **Albanian on CosyVoice 3**
  ([recipe card](https://huggingface.co/nardi/cosyvoice3-albanian-llm)):
  a new language added with 55 h and LoRA (r=32) on the LLM only,
  flow decoder and vocoder frozen; no CER/MOS published.

Few-step sampling (flow family): **guidance distillation in the
ZipVoice style**, target 4–8 NFE. 1-NFE text-to-mel is not a goal.
Reimplementing the method from the Apache-2.0
[code](https://github.com/k2-fsa/ZipVoice) and
[paper](https://arxiv.org/abs/2506.13053) is allowed; using ZipVoice
weights is not (deny-list, [ADR 0014](0014-licensing-gate.md)).

Vocoder: the shared vocoder is **additionally fine-tuned on mels
produced by our own acoustic model**, not only on ground-truth mels, so
it learns to render the acoustic model's actual output distribution.
Published by others: this step cut WER from 3.89% to 1.75% in
[Antalia-2 Mini](https://arxiv.org/abs/2611.13811) at adjacent
checkpoints.

Post-training (Phase 2, in this order): **LoRA SFT, then one round of
rejection fine-tuning (RAFT), and only then optional DPO or token-level
rewards**. UTMOS/DNSMOS are never used as a reward or a gate
([evaluation](../reference/evaluation.md)).

A from-scratch flow DiT becomes **Phase 2 research**, not a Phase 1
fallback. Its 2026 form, suggested by the review: a tokenizer-free
flow DiT over the continuous latents of a frozen 16 kHz-in/48 kHz-out
audio VAE with character input, as published in
[FreyaTTS](https://arxiv.org/abs/2607.09530) (183M, Apache-2.0) —
48 kHz from the decoder instead of a bandwidth-extension stage
([research basis](../explanation/research-basis.md)).

### Consequences

- Good: Phase 1 starts from strong pretrained priors; compute fits
  Colab-scale budgets.
- Good: one pilot, one dataset, comparable measurements across
  candidates; the choice is auditable.
- Bad: Tajik transfer is unproven. If no base reaches the gate, releases
  slip; the pilot result is published either way.
- Bad: base architectures constrain Phase 1 design choices; the
  original from-scratch design (including the VAE-latent flow variant)
  waits for Phase 2.
- Bad: guidance distillation is a separate training stage to implement
  and validate.

### Confirmation

The pilot report records per-candidate CER (with the ground-truth CER
floor), native MOS/CMOS, and latency, and names the winner per family
with numbers. The release gate is unchanged (native-rater MOS).
Licensing-gate rows are verified before any base is used for training.

## Pros and cons of the options

### From scratch in Phase 1

- Good: full architectural freedom; no upstream license dependency.
- Bad: 10–20 h of Tajik is far below what these architectures need;
  compute exceeds Colab scale; quality risk is highest exactly where
  data is scarcest.

### Adapt permissive bases in one pilot

- Good: pretrained priors; measurable candidate comparison; licenses
  permit commercial adaptation.
- Bad: no Tajik in any base; transfer is the central unknown; the
  architecture follows the chosen base.

### Adapt the LM only, flow from scratch

- Good: keeps the original flow design.
- Bad: the flow family is the Phase 1 default and must ship first;
  giving it the harder training path inverts the risk.

## More information

- [ADR 0002](0002-hybrid-model-family.md) — the family split this ADR
  amends.
- [ADR 0011](0011-tajik-asr-and-evaluation.md) — how the pilot is
  measured.
- [ADR 0014](0014-licensing-gate.md) — the gate every base must clear.
- [Models explanation](../explanation/models.md).
- [ZipVoice paper](https://arxiv.org/abs/2506.13053) and
  [code](https://github.com/k2-fsa/ZipVoice) — the distillation
  method reimplemented, never the weights.
- [Research basis](../explanation/research-basis.md) — public summary
  of the SOTA review behind this decision.
- Revisit when the pilot measures Tajik transfer, or when Phase 2
  from-scratch research (the VAE-latent flow variant) produces a
  measured alternative.
