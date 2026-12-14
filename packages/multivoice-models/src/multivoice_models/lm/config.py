"""Configuration for multivoice-lm.

Defaults follow docs/reference/configuration.md and
docs/explanation/models.md. The base LLM checkpoint is a candidate:
its license must clear the gate in docs/legal/third-party-models.md
before use; the fallback is training from Qwen2.5-0.5B on own tokens.
"""

from dataclasses import dataclass
from typing import Literal

from multivoice_models.errors import ConfigError


@dataclass(frozen=True)
class LmConfig:
    """Hyperparameters of the speech-LM family.

    Attributes:
        family: Model family name.
        language: BCP 47 language tag.
        lm_base_model: Candidate permissively licensed base LLM.
        speech_token_rate_hz: Semantic speech token rate.
        speech_codebook_size: Single supervised semantic codebook size.
        sample_rate: Base synthesis rate in Hz.
        mel_bins: Log-mel frequency bins (shared mel space with flow).
        speaker_prompt_seconds: Min/max zero-shot cloning reference.
        nfe: Flow steps of the token-to-mel decoder.
        cfg_text: Guidance scale on text.
        cfg_speaker: Guidance scale on speaker.
        precision: Training/inference precision.
        ema_decay: EMA decay; EMA weights are used for eval and release.
    """

    family: Literal["multivoice-lm"] = "multivoice-lm"
    language: str = "tg"
    lm_base_model: str = "Qwen/Qwen2.5-0.5B"
    speech_token_rate_hz: int = 25
    speech_codebook_size: int = 6561
    sample_rate: int = 24000
    mel_bins: int = 100
    speaker_prompt_seconds: tuple[float, float] = (3.0, 15.0)
    nfe: int = 8
    cfg_text: float = 2.0
    cfg_speaker: float = 2.0
    precision: Literal["bf16", "fp16", "fp32"] = "bf16"
    ema_decay: float = 0.999

    def __post_init__(self) -> None:
        """Validate the configuration values."""
        if self.sample_rate <= 0 or self.mel_bins <= 0:
            raise ConfigError("sample_rate and mel_bins must be positive")
        if self.speech_token_rate_hz <= 0 or self.speech_codebook_size <= 0:
            raise ConfigError("speech token rate and codebook size must be positive")
        if self.nfe < 1:
            raise ConfigError("nfe must be at least 1")
        if not 0.0 < self.ema_decay < 1.0:
            raise ConfigError("ema_decay must be in (0, 1)")
        low, high = self.speaker_prompt_seconds
        if not 0.0 < low <= high:
            raise ConfigError("speaker_prompt_seconds must be a positive (min, max) pair")
