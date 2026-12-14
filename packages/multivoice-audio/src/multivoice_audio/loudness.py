"""Loudness measurement and normalization.

The loudness estimate is a documented approximation: ungated RMS with
the K-weighting offset of ITU-R BS.1770 (-0.691 dB), not a full EBU
R128 gated measurement. It is deterministic and adequate for consistent
speech levels; a gated measurement is planned.
"""

import math

import numpy as np
from numpy.typing import NDArray

from multivoice_audio.limiter import limit_true_peak

_K_WEIGHTING_OFFSET_DB = 0.691


def approximate_loudness_lufs(audio: NDArray[np.float64]) -> float:
    """Estimate integrated loudness in LUFS (ungated RMS approximation).

    Args:
        audio: Input samples.

    Returns:
        Approximate loudness; negative infinity for digital silence.
    """
    rms = float(np.sqrt(np.mean(np.square(audio))))
    if rms == 0.0:
        return -math.inf
    return 20.0 * math.log10(rms) - _K_WEIGHTING_OFFSET_DB


def normalize_loudness(
    audio: NDArray[np.float64],
    target_lufs: float = -16.0,
    true_peak_dbtp: float = -1.0,
) -> NDArray[np.float64]:
    """Scale audio to a loudness target, then limit peaks.

    Args:
        audio: Input samples.
        target_lufs: Loudness target (-16 for speech, -14 for social).
        true_peak_dbtp: Peak ceiling applied after gain.

    Returns:
        Loudness-normalized, peak-limited audio. Silence is returned
        unchanged.
    """
    current = approximate_loudness_lufs(audio)
    if math.isinf(current):
        return audio.copy()
    gain = 10.0 ** ((target_lufs - current) / 20.0)
    return limit_true_peak(audio * gain, true_peak_dbtp)
