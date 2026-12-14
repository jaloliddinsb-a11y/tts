"""The audio-render pipeline: resample, loudness, limit, spatial."""

import numpy as np
from numpy.typing import NDArray

from multivoice_audio.errors import AudioError
from multivoice_audio.loudness import normalize_loudness
from multivoice_audio.resample import resample
from multivoice_audio.spec import AudioRenderSpec
from multivoice_audio.stereo import render_stereo


def render(
    audio: NDArray[np.float64], sample_rate: int, spec: AudioRenderSpec
) -> NDArray[np.float64]:
    """Render mono synthesis output to the requested quality.

    Args:
        audio: Mono vocoder output (1-D float samples).
        sample_rate: Synthesis sample rate in Hz.
        spec: Requested output quality.

    Returns:
        Frames x channels audio. Bandwidth extension is resampling-only
        for now (a BWE model / 48 kHz vocoder is planned); encoding to
        the requested format is a separate stage.

    Raises:
        AudioError: If the input is not mono or the rate is invalid.
    """
    if audio.ndim != 1:
        raise AudioError("base synthesis is mono; expected 1-D input")
    if sample_rate <= 0:
        raise AudioError("sample_rate must be positive")
    signal = resample(audio, sample_rate, spec.sample_rate)
    signal = normalize_loudness(signal, spec.loudness_lufs, spec.true_peak_dbtp)
    if spec.spatial == "stereo":
        return render_stereo(signal, spec.sample_rate)
    return signal.reshape(-1, 1)
