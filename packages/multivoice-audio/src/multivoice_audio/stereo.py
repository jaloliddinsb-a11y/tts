"""Mono-compatible stereo rendering: early reflections + mid/side width.

Speech is synthesized mono; stereo value comes from spatial
post-processing, not duplicated channels. The downmix (L+R)/2 is
gain-matched to the input loudness, so summing back to mono preserves
level (mono compatibility is checked in evaluation).
"""

import numpy as np
from numpy.typing import NDArray

from multivoice_audio.errors import AudioError

_LEFT_REFLECTIONS: tuple[tuple[float, float], ...] = ((0.0071, 0.30), (0.0137, 0.18))
_RIGHT_REFLECTIONS: tuple[tuple[float, float], ...] = ((0.0093, 0.30), (0.0179, 0.18))


def _add_reflections(
    audio: NDArray[np.float64], sample_rate: int, pattern: tuple[tuple[float, float], ...]
) -> NDArray[np.float64]:
    result = audio.copy()
    for delay_seconds, gain in pattern:
        delay = round(delay_seconds * sample_rate)
        if 0 < delay < audio.size:
            result[delay:] += gain * audio[:-delay]
    return result


def render_stereo(
    audio: NDArray[np.float64], sample_rate: int, width: float = 0.3
) -> NDArray[np.float64]:
    """Render mono speech to stereo with subtle spatial widening.

    Args:
        audio: Mono input samples (1-D).
        sample_rate: Sample rate in Hz.
        width: Mid/side widening factor in [0, 1]; 0 collapses to
            dual-mono, 1 preserves the full reflection difference.

    Returns:
        Frames x 2 stereo audio whose mono downmix matches the input
        loudness.

    Raises:
        AudioError: If the input is not mono or parameters are invalid.
    """
    if audio.ndim != 1:
        raise AudioError("render_stereo expects mono (1-D) input")
    if sample_rate <= 0:
        raise AudioError("sample_rate must be positive")
    if not 0.0 <= width <= 1.0:
        raise AudioError("width must be in [0, 1]")
    left = _add_reflections(audio, sample_rate, _LEFT_REFLECTIONS)
    right = _add_reflections(audio, sample_rate, _RIGHT_REFLECTIONS)
    mid = (left + right) / 2.0
    side = (left - right) / 2.0
    left = mid + width * side
    right = mid - width * side
    input_rms = float(np.sqrt(np.mean(np.square(audio))))
    mid_rms = float(np.sqrt(np.mean(np.square(mid))))
    if input_rms > 0.0 and mid_rms > 0.0:
        correction = input_rms / mid_rms
        left = left * correction
        right = right * correction
    return np.stack([left, right], axis=1)
