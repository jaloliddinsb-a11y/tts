# multivoice-models

Model interfaces, configurations, and the runnable training skeleton
for MultiVoice. No trained weights and no quality claims: the skeleton
exists so recipes can be exercised end to end on CPU before the Phase 1
adaptation pilot.

- `base.py` — `AcousticModel`, `Vocoder`, `SpeakerEncoder`,
  `Watermarker` protocols; `SynthesisRequest` and `AudioChunk`
  dataclasses (PCM16 bytes).
- `registry.py` — name-to-factory `Registry` for components.
- `flow/config.py` — `FlowConfig` with `tiny` (smoke-test) and `base`
  (design-budget) presets.
- `flow/mel.py`, `flow/model.py`, `flow/matching.py`, `flow/vocoder.py`
  — torch implementation: log-mel front end, filler-token DiT velocity
  field, OT conditional flow matching loss, Euler/midpoint sampler, and
  a debug-only Griffin-Lim vocoder.
- `training/` — resumable trainer: TOML configs, WebDataset tar shards
  and JSONL manifests, bucketed batching, safetensors checkpoints
  (ADR 0008), EMA, bf16/fp16/fp32, CLI
  `python -m multivoice_models.training --config <toml> [--resume auto]`.
- `lm/config.py` — `LmConfig` (multivoice-lm, Phase 2).

Importing `multivoice_models` never imports torch; torch code lives in
modules imported only when used, behind the optional extras:

- `train` — torch from PyPI (CUDA wheels on Linux): use it on Colab and
  rented GPUs (`uv sync --all-packages --extra train`, or
  `pip install "multivoice-models[train]"`). For another CUDA version
  install torch first from the matching PyTorch index.
- `cpu` — the same packages with the CPU-only torch wheel, for CI and
  laptops (`uv sync --all-packages --extra cpu`). Mutually exclusive
  with `train`.

Defaults follow
`docs/reference/configuration.md`; architecture sizes are design
budgets from `docs/explanation/models.md`.

Planned: adaptation from permissive bases (ADR 0010), the shared
Vocos-style vocoder, speaker encoder, AudioSeal watermarking, bandwidth
extension / 48 kHz vocoder, ONNX and TensorRT export, and the
evaluation suite.
