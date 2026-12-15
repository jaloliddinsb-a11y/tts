---
title: Models
description: The two MultiVoice model families - multivoice-flow and multivoice-lm - their adaptation pilot, architectures, budgets, and trade-offs.
---

# Models

MultiVoice ships two model families that share the text frontend, the
vocoder, the speaker encoder, and the watermark. This page explains
what each family is, why the project is hybrid, and what the trade-offs
are. The decision records are
[ADR 0002](../adr/0002-hybrid-model-family.md) (family split) and
[ADR 0010](../adr/0010-adapt-permissive-bases.md) (adaptation instead of
from-scratch training).

!!! note "Status"

    Neither family is trained yet (Phase 0). In Phase 1 both are
    **adapted from permissively licensed bases in one pilot**, not
    trained from scratch. Parameter budgets below are design budgets,
    and latency figures are targets to be confirmed by benchmark, not
    measurements.

## The adaptation pilot (Phase 1)

Neither family is trained from scratch in Phase 1. Both are adapted
from permissively licensed bases on the **same 10–20 h Tajik pilot
set**, and the winning candidate per family is picked by measurement:
independent-ASR CER with the ground-truth floor, native-rater MOS/CMOS
([evaluation](../reference/evaluation.md),
[ADR 0011](../adr/0011-tajik-asr-and-evaluation.md)).

| Family | Candidate base | Weights license |
|---|---|---|
| `multivoice-lm` | [FunAudioLLM/Fun-CosyVoice3-0.5B-2512](https://huggingface.co/FunAudioLLM/Fun-CosyVoice3-0.5B-2512) | Apache-2.0 |
| `multivoice-lm` | [Qwen/Qwen3-TTS-12Hz-0.6B-Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base) | Apache-2.0 |
| `multivoice-flow` | [meituan-longcat/LongCat-AudioDiT-1B](https://huggingface.co/meituan-longcat/LongCat-AudioDiT-1B) | MIT |

**None of these bases supports Tajik.** Transfer to Tajik is the
project's central unknown; the pilot exists to measure it. Every base
clears the [licensing gate](../legal/third-party-models.md)
([ADR 0014](../adr/0014-licensing-gate.md)) before use. A from-scratch
flow DiT is Phase 2 research, not a Phase 1 fallback; its planned
2026 form is tokenizer-free — a flow DiT over the continuous latents
of a frozen 16 kHz-in/48 kHz-out audio VAE with character input, as
published by others in [FreyaTTS](https://arxiv.org/abs/2607.09530)
([research basis](research-basis.md)).

The pilot's shape follows precedents published by others: an
[Irish adaptation of Qwen3-TTS](https://arxiv.org/abs/2610.38384)
with 12.8 h took CER 0.437 → 0.225 (fine-tuned) → 0.159 (one rejection
fine-tuning round), and an
[Albanian CosyVoice 3 recipe](https://huggingface.co/nardi/cosyvoice3-albanian-llm)
added a new language with 55 h and LoRA on the LLM only (no CER/MOS
published). Neither result is a Tajik measurement.

## multivoice-flow — fast, streaming

`multivoice-flow` is the default family: non-autoregressive, fast, and
built for chunked streaming. It serves the Free and Pro plans of
MultiVoice Cloud and is the first family released (Phase 1). In Phase 1
it is adapted from [LongCat-AudioDiT-1B](https://huggingface.co/meituan-longcat/LongCat-AudioDiT-1B)
(MIT); the detailed architecture follows the chosen base and is fixed
by the pilot, then recorded in the released config and model card.

```mermaid
flowchart LR
    graphemes["Normalized graphemes<br/>+ stress + breaks"] --> dit["Flow-matching DiT<br/>adapted base, 4-8 NFE"]
    speaker["Speaker prompt (5-15 s)<br/>+ global speaker embedding"] --> dit
    dit --> acoustic["Acoustic representation<br/>(mel or waveform latent, per base)"]
    acoustic --> vocoder["Shared vocoder / decoder"]
    vocoder --> out["Mono audio"]
```

Design points:

- **Text input**: normalized Tajik Cyrillic graphemes/BPE with stress
  and phrase-break marks ([ADR 0012](../adr/0012-graphemes-first-ipa-override.md)).
  IPA pronunciation overrides come from the frontend's lexicon and
  SSML, not from a mandatory G2P path.
- **Conditional flow matching** (rectified-flow style), non-autoregressive:
  the whole utterance is produced in parallel. The acoustic
  representation (mel or waveform latent) follows the adapted base.
- **Speaker conditioning**: an in-context speaker prompt (a 5–15 s
  reference) plus a global speaker embedding from the shared speaker
  encoder, enabling zero-shot voice prompting without per-speaker
  fine-tuning.
- **Few-step inference**: **guidance distillation in the ZipVoice
  style**, targeting 4–8 NFE (neural function evaluations). 1-NFE
  text-to-mel is not a goal. The method is reimplemented from the
  Apache-2.0 [code](https://github.com/k2-fsa/ZipVoice) and
  [paper](https://arxiv.org/abs/2506.13053); ZipVoice weights are never
  used ([ADR 0014](../adr/0014-licensing-gate.md)).
- **Chunked streaming**: synthesize sentence-by-sentence and
  overlap-add. Target: first audio in under 300 ms on an L4/A10-class
  GPU (target, to be confirmed by benchmark).

### Training skeleton (runnable, smoke tests only)

`packages/multivoice-models` ships a compact, runnable flow-matching
skeleton so the training recipe is exercised end to end before the
adaptation pilot. It is **not** the Phase 1 adapted base and makes no
quality claims; the `tiny` preset (~1M parameters) exists for CPU smoke
tests, and the `base` preset records the from-scratch design budget
(~200M). Concrete choices where the design leaves room:

- **Length handling: filler tokens.** The encoded phoneme sequence
  occupies the first mel frames and a learned filler embedding fills
  the rest (ZipVoice-style), so no forced-alignment duration labels are
  needed to run the recipe. The explicit duration predictor of
  [ADR 0002](../adr/0002-hybrid-model-family.md)
  (`FlowConfig.duration_predictor`) belongs to the adapted Phase 1
  base; the skeleton rejects `duration_predictor=True`.
- **Frame positions: fixed sinusoidal, absolute.** The acoustic DiT
  adds sinusoidal frame-position features after the input projection.
  Without them every filler frame looks the same (up to the noisy mel),
  so the velocity field would be permutation-equivariant over the
  filler region and could not tell early from late frames; the flow
  time step is shared by the whole utterance and cannot help. Absolute
  sinusoids were chosen over RoPE because they add no parameters,
  mirror the text encoder, leave the attention blocks untouched, and
  keep padding invariance: positions count from the first frame, padded
  keys are masked, and the phoneme prefix and the filler region are
  anchored to the utterance start in the same way during training and
  sampling. A regression test pins the behavior with non-zero weights.
- **DiT blocks** use adaptive LayerNorm conditioned on the flow time
  step, with one shared modulation network plus per-block learned
  offsets (adaLN-single) to keep the compact preset small.
- **Phoneme encoder**: a small pre-norm transformer over token
  embeddings from the `multivoice-text` inventory, with a learned
  language embedding. The `text_encoder` config name describes the
  Phase 1 design, not the skeleton.
- **Objective and sampler**: optimal-transport conditional flow
  matching (`x_t = (1 - (1 - σ_min) t) x0 + t x1`, velocity target),
  classifier-free guidance dropout of the text condition, and an
  Euler/midpoint ODE sampler. `FlowConfig.nfe` is a budget of velocity
  evaluations: Euler spends one per solver step and midpoint two, so
  midpoint integrates `nfe // 2` steps (`solver_steps` converts; midpoint
  needs an even `nfe`). Guidance doubles the batch, not the count.
  Sampling takes per-example frame lengths; frames past an example's
  length are masked and returned as zeros. The dev loss is the total
  squared error over the total number of valid mel elements.
- **Mel front end**: pure-torch log-mel (`torch.stft` + an HTK-style
  mel filterbank), parameters from the config; no torchaudio
  dependency.
- **Vocoder**: a Griffin-Lim fallback implementing the `Vocoder`
  protocol, **debugging only** — never for releases or evaluation. The
  shared Vocos-style vocoder is planned.
- **Speaker conditioning**: an optional global speaker embedding input;
  the speaker prompt encoder is out of scope for the skeleton.

The trainer (`multivoice_models.training`) is resumable with
safetensors checkpoints ([ADR 0008](../adr/0008-safetensors-only-checkpoints.md));
see [train on Colab](../how-to/train-on-colab.md). Its consistency rules:

- **Accumulation.** One optimizer step consumes exactly `grad_accum`
  micro-batches; the group counter is independent of the epoch cursor,
  so accumulation carries across epoch boundaries and epochs shorter
  than `grad_accum` still progress.
- **Stops and interrupts.** SIGTERM and the first SIGINT only request a
  stop, honored at the next optimizer-step boundary, where no gradient
  is pending; the final checkpoint is written there. A second signal, or
  any exception, aborts without saving, leaving the last committed
  checkpoint intact. Evaluation swaps in the EMA weights inside
  `try`/`finally` and always restores the live weights and the mode.
- **Checkpoints.** A step directory is written to a hidden temporary
  directory, fsynced, and renamed into place; committed directories are
  never rewritten (saving a committed step is a no-op). `state.json`
  records every file's size, discovery accepts only complete
  directories, and pruning touches only complete, canonically named
  ones. A new best dev loss is committed immediately (or, if this
  run already committed that step, the existing directory is reused) and
  recorded in an atomically replaced `best.json` (step, metric, `run_id`)
  next to the step directories; the immutable `state.json` is never
  edited. Pruning and resume read the pointer, and the previous best is
  kept until the pointer moves.
- **Run identity.** Every run has a `run_id`, stored in `state.json`
  (a fork also records `parent_run_id`). A fresh run is refused in a
  checkpoint directory that already holds checkpoints; set
  `checkpoint.run_name` to give it its own namespace
  (`<dir>/<run_name>`). Resuming checkpoints inside a directory is only
  allowed from the newest one, so history is never overwritten; to branch
  from an older checkpoint, resume it with a new, unused `run_name`,
  which starts a new run (new `run_id`) that records its parent. Skipping
  a repeated save of a committed step is only allowed when that directory
  has the same `run_id` and the same recorded state; anything else is an
  error, never a silent success.
- **Skipped steps.** A step with non-finite gradients (an fp16 overflow
  the GradScaler skips, or NaN/Inf without a scaler) changes nothing:
  the step counter, EMA, and learning-rate schedule do not advance. The
  full GradScaler state is stored in `state.json`.
- **Recipe.** Checkpoints record the seed, batch size, shuffle,
  accumulation, schedule inputs, optimizer hyperparameters, and the
  dataset identity (the shard index fingerprint when the data came from
  the pipeline, plus sample count and a digest of the lengths). Resuming
  with a different recipe is an error naming the differing fields;
  `allow_recipe_change = true` continues on purpose (a changed data
  order restarts at the start of the current epoch).

### Installing torch

The training code needs the `train` extra of `multivoice-models`. It
takes torch from PyPI, which gives CUDA wheels on Linux and is what a
Colab or rented-GPU session should use:

```bash
uv sync --all-packages --extra train
# or, without uv:
pip install "multivoice-models[train]"
```

For another CUDA version install torch first from its index, for
example `pip install torch --index-url https://download.pytorch.org/whl/cu128`,
and then the package. The `cpu` extra is the same set of packages with
the CPU-only torch wheel from the PyTorch index; CI and laptops use it
(`uv sync --all-packages --extra cpu`). The two extras are mutually
exclusive in the lockfile, so pick one. Without either, `import
multivoice_models` still works and the torch modules are simply not
importable; CI type-checks them in the CPU job. With `device = "auto"`
the trainer falls back to CPU when CUDA is unavailable and logs the
device it picked, so check that line (or `torch.cuda.is_available()`)
before a long run.

## multivoice-lm — premium expressiveness and cloning

`multivoice-lm` is the premium family (Phase 2 release): a
speech-LM pipeline that trades latency for expressiveness and cloning
quality. It powers the "HD voice" option of the Business plan. Its
adaptation happens in the same Phase 1 pilot, on the same data, with
two candidates:

- [FunAudioLLM/Fun-CosyVoice3-0.5B-2512](https://huggingface.co/FunAudioLLM/Fun-CosyVoice3-0.5B-2512)
  (Apache-2.0) — a CosyVoice-style LM with a flow-matching token-to-mel
  decoder.
- [Qwen/Qwen3-TTS-12Hz-0.6B-Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base)
  (Apache-2.0) — a 0.6B speech LM with a 12 Hz multi-codebook speech
  tokenizer.

The winner is picked by pilot measurement. Token rate and codebook
layout follow the chosen base; neither base supports Tajik.

```mermaid
flowchart LR
    text["Normalized graphemes"] --> lm["Speech LM<br/>0.5-0.6B, adapted base"]
    lm --> tokens["Speech tokens<br/>(rate and codebooks per base)"]
    tokens --> decoder["Flow-matching token-to-mel decoder"]
    speaker["Speaker prompt (3-15 s)"] --> lm
    speaker --> decoder
    decoder --> mel["Log-mel"]
    mel --> vocoder["Shared vocoder"]
    vocoder --> out["Audio"]
```

Design points:

- **Speech LM**: a decoder-only LM (0.5–0.6B in the candidates)
  predicting speech tokens, adapted to Tajik in the pilot.
- **Token-to-mel decoder**: a flow-matching model conditioned on the
  speech tokens and speaker, feeding the shared vocoder.
- **Bistreaming**: text in, audio out, in both directions
  incrementally; zero-shot cloning from a 3–15 s reference (design
  target).
- **No from-scratch fallback in Phase 1**: if no candidate clears the
  licensing gate or the pilot measurements, the release slips; it is
  not replaced by an unverified checkpoint or a from-scratch run.

## Post-training (Phase 2)

After the pilot adaptation, quality work follows a fixed order
([ADR 0010](../adr/0010-adapt-permissive-bases.md)):

1. **LoRA SFT** on curated Tajik data.
2. **One round of rejection fine-tuning (RAFT)**: sample candidates,
   keep the best by the evaluation protocol, fine-tune on them.
3. **Only then, optional DPO or token-level rewards.**

UTMOS/DNSMOS are **never** used as a reward or a gate — they are
informative screening signals only
([evaluation](../reference/evaluation.md)).

## Shared components

| Component | Choice | Used for |
|---|---|---|
| Vocoder | Vocos-style iSTFT (MIT reference implementation), trained/fine-tuned on Tajik + Persian and **additionally on mels produced by our own acoustic model** — published by others: this step cut WER 3.89% → 1.75% in [Antalia-2 Mini](https://arxiv.org/abs/2611.13811); native 48 kHz generation/vocoding preferred (VoxCPM2 and BigVGAN-v2 44 kHz under evaluation), BWE as fallback ([audio quality](audio-quality.md)) | mel → waveform |
| Speaker encoder | ECAPA/WavLM-based, permissive license; the WavLM-SV checkpoint needs counsel ([ADR 0014](../adr/0014-licensing-gate.md)) | cloning, speaker similarity eval, consent verification |
| Watermark | AudioSeal (MIT) on every output; **production detector weights are not published** — verification through a rate-limited hosted API and a signed manifest/fingerprint registry ([ADR 0013](../adr/0013-private-watermark-detector.md)) | attribution and abuse investigation |
| Audio render | `multivoice-audio` module (Apache-2.0) | resampling, loudness, spatial rendering ([audio quality](audio-quality.md)) |
| Export | ONNX + TensorRT for flow and vocoder; LM served with continuous batching | deployment |

## Parameter budgets

Design budgets (estimates with assumptions), not measured sizes. In
Phase 1 the sizes follow the adapted bases.

| Component | Budget | Assumption |
|---|---|---|
| `multivoice-flow` | follows the base (~1B for the LongCat-AudioDiT-1B candidate) | adapted, not from scratch; serving budget confirmed by benchmark |
| `multivoice-lm` speech LM | 0.5B (Fun-CosyVoice3) or 0.6B (Qwen3-TTS) | candidate sizes; winner picked by pilot |
| Token-to-mel decoder | follows the chosen base | same mel space as the vocoder |
| Vocoder | small (iSTFT-based) | Vocos-style designs are compact |
| Speaker encoder | per chosen checkpoint | off-the-shelf ECAPA/WavLM |

## Why hybrid

One family cannot serve both goals well:

- A non-autoregressive flow model gives parallel generation, exact
  length control, and cheap streaming — but limited expressiveness
  compared with an autoregressive speech LM.
- A speech LM gives prosody, expressiveness, and strong zero-shot
  cloning — but autoregressive token generation costs latency and GPU
  time, which is unacceptable for a free tier and interactive use.

Sharing the frontend, vocoder, and speaker encoder means the two
families split only the acoustic modeling layer, so data and
improvements compound instead of forking the stack.

## Trade-offs

| Dimension | `multivoice-flow` | `multivoice-lm` |
|---|---|---|
| First-audio latency | target < 300 ms (L4/A10-class, warm) | higher; bistreaming mitigates, not measured yet |
| Generation | non-autoregressive, guidance-distilled 4–8 NFE target | autoregressive tokens + flow decoder |
| Expressiveness | good; controlled by prompt and guidance | premium; the reason the family exists |
| Cloning | zero-shot prompt, 5–15 s | zero-shot, 3–15 s, premium similarity |
| Serving cost | low; ONNX/TensorRT export | higher; continuous batching needed |
| Cloud plans | Free and Pro (default) | Business "HD voice" |
| Release phase | 1 | 2 (adapted in the Phase 1 pilot) |

All quality and latency statements are targets until the
[evaluation suite](../reference/evaluation.md) measures them; results
ship in the model cards ([flow](../model-cards/multivoice-flow.md),
[lm](../model-cards/multivoice-lm.md)).
