# multivoice-models

Model interfaces and configurations for MultiVoice. No trained weights
and no torch dependency yet: this package defines the contracts that
the training recipes and the inference server implement.

- `base.py` — `AcousticModel`, `Vocoder`, `SpeakerEncoder`,
  `Watermarker` protocols; `SynthesisRequest` and `AudioChunk`
  dataclasses (PCM16 bytes).
- `registry.py` — name-to-factory `Registry` for components.
- `flow/config.py` — `FlowConfig` (multivoice-flow, Phase 1).
- `lm/config.py` — `LmConfig` (multivoice-lm, Phase 2).

Defaults follow `docs/reference/configuration.md`; architecture sizes
are design budgets from `docs/explanation/models.md`. Install the
optional `train` extra (`uv sync --extra train`) for torch when the
training recipes land.

Planned: concrete flow/LM implementations, vocoder, speaker encoder,
AudioSeal watermarking, bandwidth extension / 48 kHz vocoder, ONNX and
TensorRT export, and the evaluation suite.
