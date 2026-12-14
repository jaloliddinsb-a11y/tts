"""Open audio-render post-processing: resample, loudness, limit, stereo."""

from multivoice_audio.errors import AudioError, RenderSpecError
from multivoice_audio.limiter import limit_true_peak
from multivoice_audio.loudness import approximate_loudness_lufs, normalize_loudness
from multivoice_audio.render import render
from multivoice_audio.resample import resample
from multivoice_audio.spec import AudioRenderSpec
from multivoice_audio.stereo import render_stereo

__version__ = "0.0.1"

__all__ = [
    "AudioError",
    "AudioRenderSpec",
    "RenderSpecError",
    "__version__",
    "approximate_loudness_lufs",
    "limit_true_peak",
    "normalize_loudness",
    "render",
    "render_stereo",
    "resample",
]
