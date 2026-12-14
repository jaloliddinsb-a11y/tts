"""MultiVoice model interfaces, registry, and per-family configs."""

from multivoice_models.base import (
    AcousticModel,
    AudioChunk,
    SpeakerEncoder,
    SynthesisRequest,
    Vocoder,
    Watermarker,
)
from multivoice_models.errors import ConfigError, ModelsError, RegistryError
from multivoice_models.flow.config import FlowConfig
from multivoice_models.lm.config import LmConfig
from multivoice_models.registry import Registry

__version__ = "0.0.1"

__all__ = [
    "AcousticModel",
    "AudioChunk",
    "ConfigError",
    "FlowConfig",
    "LmConfig",
    "ModelsError",
    "Registry",
    "RegistryError",
    "SpeakerEncoder",
    "SynthesisRequest",
    "Vocoder",
    "Watermarker",
    "__version__",
]
