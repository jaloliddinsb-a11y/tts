"""Configuration for multivoice-flow.

Defaults follow docs/reference/configuration.md; architecture sizes are
design budgets (docs/explanation/models.md), not tuned values.
"""

from dataclasses import dataclass
from typing import Literal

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
        nfe: Flow steps at inference (distilled target range 4-8).
        cfg_text: Classifier-free guidance scale on text.
        cfg_speaker: Classifier-free guidance scale on speaker.
        streaming: Chunked sentence streaming with overlap-add.
        precision: Training/inference precision.
        ema_decay: EMA decay; EMA weights are used for eval and release.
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

    def __post_init__(self) -> None:
        """Validate the configuration values."""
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
