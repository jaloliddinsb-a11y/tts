"""High-quality sample-rate conversion via soxr."""

import numpy as np
import soxr
from numpy.typing import NDArray

from multivoice_audio.errors import AudioError


def resample(audio: NDArray[np.float64], orig_sr: int, target_sr: int) -> NDArray[np.float64]:
    """Resample audio between sample rates.

    Args:
        audio: Input samples (mono 1-D or frames x channels).
        orig_sr: Input sample rate in Hz.
        target_sr: Output sample rate in Hz.

    Returns:
        Resampled float64 audio.

    Raises:
        AudioError: If a sample rate is not positive.
    """
    if orig_sr <= 0 or target_sr <= 0:
        raise AudioError("sample rates must be positive")
    if orig_sr == target_sr:
        return audio.copy()
    return np.asarray(soxr.resample(audio, orig_sr, target_sr), dtype=np.float64)
