"""Configuration for multivoice-flow.

Defaults follow docs/reference/configuration.md; architecture sizes are
design budgets (docs/explanation/models.md), not tuned values.
"""

from dataclasses import dataclass
from typing import Literal, Self

from multivoice_models._validation import validate_fields
from multivoice_models.errors import ConfigError


@dataclass(frozen=True)
class FlowConfig:
    """Hyperparameters of the flow-matching DiT family.

    Attributes:
        family: Model family name.
        language: BCP 47 language tag (language token/embedding).
        sample_rate: Base synthesis rate in Hz.
        mel_bins: Log-mel frequency bins.
        dit_layers: DiT transformer depth (design budget ~150-300M params).
        dit_hidden: DiT hidden width.
        dit_heads: DiT attention heads.
        text_encoder: Phoneme encoder architecture.
        duration_predictor: Explicit durations for exact length control.
        speaker_prompt_seconds: Min/max reference prompt length.
        nfe: Velocity-field evaluations per sample at inference (distilled target
            range 4-8). Euler spends one evaluation per solver step, midpoint two,
            so midpoint integrates ``nfe // 2`` steps and requires an even ``nfe``.
            Classifier-free guidance doubles the batch, not the count.
        cfg_text: Classifier-free guidance scale on text.
        cfg_speaker: Classifier-free guidance scale on speaker.
        streaming: Chunked sentence streaming with overlap-add.
        precision: Training/inference precision.
        ema_decay: EMA decay; EMA weights are used for eval and release.
        n_fft: STFT size of the log-mel front end (even, so that centered
            frames number ``samples // hop_length + 1``).
        hop_length: STFT hop of the log-mel front end, in samples.
        win_length: STFT analysis window length, in samples.
        fmin: Lowest mel filterbank frequency in Hz.
        fmax: Highest mel filterbank frequency in Hz; None means Nyquist. Must
            lie above ``fmin`` (the effective Nyquist applies when None).
        text_layers: Phoneme encoder transformer depth.
        ffn_mult: Feed-forward expansion factor in transformer blocks.
        sigma_min: OT-path noise floor in x_t = (1 - (1 - sigma_min) t) x0 + t x1.
        text_cfg_dropout: Probability of dropping the text condition in training.
        sampler: ODE solver used at inference.
    """

    family: Literal["multivoice-flow"] = "multivoice-flow"
    language: str = "tg"
    sample_rate: int = 24000
    mel_bins: int = 100
    dit_layers: int = 12
    dit_hidden: int = 1024
    dit_heads: int = 16
    text_encoder: str = "convnext-v2"
    duration_predictor: bool = True
    speaker_prompt_seconds: tuple[float, float] = (5.0, 15.0)
    nfe: int = 8
    cfg_text: float = 2.0
    cfg_speaker: float = 2.0
    streaming: bool = True
    precision: Literal["bf16", "fp16", "fp32"] = "bf16"
    ema_decay: float = 0.999
    n_fft: int = 1024
    hop_length: int = 256
    win_length: int = 1024
    fmin: float = 0.0
    fmax: float | None = None
    text_layers: int = 4
    ffn_mult: int = 4
    sigma_min: float = 1e-5
    text_cfg_dropout: float = 0.2
    sampler: Literal["euler", "midpoint"] = "euler"

    def __post_init__(self) -> None:
        """Validate field types, then the value ranges."""
        validate_fields(self)
        if self.sample_rate <= 0 or self.mel_bins <= 0:
            raise ConfigError("sample_rate and mel_bins must be positive")
        if self.dit_layers <= 0 or self.dit_hidden <= 0 or self.dit_heads <= 0:
            raise ConfigError("DiT depth, width, and heads must be positive")
        if self.dit_hidden % self.dit_heads != 0:
            raise ConfigError("dit_hidden must be divisible by dit_heads")
        if self.nfe < 1:
            raise ConfigError("nfe must be at least 1")
        if not 0.0 < self.ema_decay < 1.0:
            raise ConfigError("ema_decay must be in (0, 1)")
        low, high = self.speaker_prompt_seconds
        if not 0.0 < low <= high:
            raise ConfigError("speaker_prompt_seconds must be a positive (min, max) pair")
        if self.n_fft <= 0 or self.hop_length <= 0 or self.win_length <= 0:
            raise ConfigError("n_fft, hop_length, and win_length must be positive")
        if self.n_fft % 2 != 0:
            raise ConfigError("n_fft must be even")
        if self.win_length > self.n_fft:
            raise ConfigError("win_length must not exceed n_fft")
        if self.fmin < 0.0:
            raise ConfigError("fmin must not be negative")
        nyquist = self.sample_rate / 2
        if self.fmax is not None and not self.fmin < self.fmax <= nyquist:
            raise ConfigError("fmax must be in (fmin, sample_rate / 2]")
        if self.fmax is None and not self.fmin < nyquist:
            raise ConfigError("fmin must be below the Nyquist frequency (sample_rate / 2)")
        if self.sampler == "midpoint" and (self.nfe < 2 or self.nfe % 2 != 0):
            raise ConfigError("the midpoint sampler spends two evaluations per step; use even nfe")
        if self.text_layers <= 0 or self.ffn_mult <= 0:
            raise ConfigError("text_layers and ffn_mult must be positive")
        if not 0.0 <= self.sigma_min < 1.0:
            raise ConfigError("sigma_min must be in [0, 1)")
        if not 0.0 <= self.text_cfg_dropout <= 1.0:
            raise ConfigError("text_cfg_dropout must be in [0, 1]")

    @classmethod
    def tiny(cls) -> Self:
        """Return the ~1M-parameter smoke-test preset (CPU-friendly, no quality claims).

        Returns:
            A config sized so one training step runs on CPU in well under a second.
        """
        return cls(
            dit_layers=4,
            dit_hidden=128,
            dit_heads=4,
            text_layers=2,
            ffn_mult=2,
            duration_predictor=False,
            ema_decay=0.99,
        )

    @classmethod
    def base(cls) -> Self:
        """Return the documented from-scratch design-budget preset (~200M params).

        Returns:
            A config with the documented DiT depth/width. Phase 1 releases adapt
            permissive bases instead (ADR 0010); this preset is the design budget.
        """
        return cls(duration_predictor=False)
