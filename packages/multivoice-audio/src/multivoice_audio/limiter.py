"""True-peak limiting to keep encoded audio below a ceiling.

Inter-sample peaks are detected on a 4x-oversampled signal built with a
windowed-sinc FIR interpolation filter (numpy only; scipy is not a
dependency). Sample values are preserved exactly by the filter, so the
detected peak is never below the sample peak.
"""

import numpy as np
from numpy.typing import NDArray

_OVERSAMPLE = 4
_KERNEL_HALF_WIDTH = 16


def _interpolation_kernel() -> NDArray[np.float64]:
    offsets = np.arange(-_KERNEL_HALF_WIDTH, _KERNEL_HALF_WIDTH + 1, dtype=np.float64)
    kernel: NDArray[np.float64] = np.sinc(offsets / _OVERSAMPLE) * np.hamming(offsets.size)
    return kernel


_KERNEL = _interpolation_kernel()


def true_peak(audio: NDArray[np.float64]) -> float:
    """Return the 4x-oversampled true peak of a signal.

    Args:
        audio: Input samples.

    Returns:
        The maximum absolute value of the bandlimited reconstruction,
        approximated by windowed-sinc FIR interpolation; 0 for silence.
    """
    if audio.size == 0:
        return 0.0
    stuffed = np.zeros(audio.size * _OVERSAMPLE, dtype=np.float64)
    stuffed[::_OVERSAMPLE] = audio
    oversampled: NDArray[np.float64] = np.convolve(stuffed, _KERNEL, mode="full")
    return float(np.max(np.abs(oversampled)))


def limit_true_peak(audio: NDArray[np.float64], ceiling_dbtp: float = -1.0) -> NDArray[np.float64]:
    """Scale audio down if its true peak exceeds the ceiling.

    Args:
        audio: Input samples.
        ceiling_dbtp: True-peak ceiling in dBTP (default -1).

    Returns:
        Audio whose 4x-oversampled true peak is at or below the ceiling;
        a copy when no reduction is needed.
    """
    ceiling = 10.0 ** (ceiling_dbtp / 20.0)
    peak = true_peak(audio)
    if peak <= ceiling:
        return audio.copy()
    scaled: NDArray[np.float64] = audio * (ceiling / peak)
    return scaled
