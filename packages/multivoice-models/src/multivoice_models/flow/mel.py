"""Pure-torch log-mel front end for multivoice-flow.

Requires the ``train`` extra (torch). The filterbank is HTK-style
triangular mel spacing without Slaney normalization; the log floor is
1e-5, matching common TTS practice. No torchaudio dependency.
"""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from multivoice_models.errors import ConfigError
from multivoice_models.flow.config import FlowConfig

_LOG_FLOOR = 1e-5


def mel_filterbank(sample_rate: int, n_fft: int, n_mels: int, fmin: float, fmax: float) -> Tensor:
    """Build an HTK-style triangular mel filterbank.

    Args:
        sample_rate: Audio sample rate in Hz.
        n_fft: STFT size; the filterbank has ``n_fft // 2 + 1`` bins.
        n_mels: Number of mel bands.
        fmin: Lowest frequency in Hz.
        fmax: Highest frequency in Hz (at most Nyquist).

    Raises:
        ConfigError: If the band is empty or exceeds Nyquist
            (``0 <= fmin < fmax <= sample_rate / 2`` is required).

    Returns:
        A ``(n_mels, n_fft // 2 + 1)`` float32 matrix. Bands that collapse
        to zero width at coarse FFT resolution stay all-zero.
    """
    if not 0.0 <= fmin < fmax <= sample_rate / 2:
        raise ConfigError("mel band must satisfy 0 <= fmin < fmax <= sample_rate / 2")
    n_freq = n_fft // 2 + 1
    mel_min = 2595.0 * math.log10(1.0 + fmin / 700.0)
    mel_max = 2595.0 * math.log10(1.0 + fmax / 700.0)
    mel_points = torch.linspace(mel_min, mel_max, n_mels + 2)
    hz_points = 700.0 * (10.0 ** (mel_points / 2595.0) - 1.0)
    bins = torch.floor((n_fft + 1) * hz_points / sample_rate).long()
    freqs = torch.arange(n_freq, dtype=torch.float32)
    filterbank = torch.zeros(n_mels, n_freq)
    for i in range(n_mels):
        left, center, right = int(bins[i]), int(bins[i + 1]), int(bins[i + 2])
        up_width = max(center - left, 1)
        down_width = max(right - center, 1)
        filterbank[i, left:center] = (freqs[left:center] - left) / up_width
        filterbank[i, center:right] = (right - freqs[center:right]) / down_width
    return filterbank


def mel_frames(n_samples: int, hop_length: int) -> int:
    """Return the frame count of a center-padded STFT of ``n_samples`` samples."""
    return n_samples // hop_length + 1


def center_pad(waveform: Tensor, n_fft: int) -> Tensor:
    """Pad ``n_fft // 2`` samples on both ends so frames are centered.

    Reflection padding (what ``torch.stft(center=True)`` does) needs more
    than ``n_fft // 2`` input samples; shorter waveforms, down to empty
    ones, are zero-padded instead of raising. Longer inputs are
    reflected exactly as ``torch.stft`` would.

    Args:
        waveform: Waveform of shape ``(..., samples)``.
        n_fft: STFT size.

    Returns:
        The padded waveform of shape ``(..., samples + 2 * (n_fft // 2))``.
    """
    pad = n_fft // 2
    if waveform.shape[-1] > pad:
        flat = waveform.reshape(-1, 1, waveform.shape[-1])
        padded = F.pad(flat, (pad, pad), mode="reflect")
        return padded.reshape(*waveform.shape[:-1], waveform.shape[-1] + 2 * pad)
    return F.pad(waveform, (pad, pad))


class MelSpectrogram(nn.Module):
    """Log-mel spectrogram extraction with ``torch.stft``.

    Attributes:
        window: Hann analysis window (buffer).
        filterbank: Mel filterbank matrix (buffer).
    """

    window: Tensor
    filterbank: Tensor

    def __init__(self, config: FlowConfig) -> None:
        """Build the front end from a flow config.

        Args:
            config: Model config carrying sample rate and STFT/mel parameters.
        """
        super().__init__()
        self.sample_rate = config.sample_rate
        self.n_fft = config.n_fft
        self.hop_length = config.hop_length
        self.win_length = config.win_length
        fmax = config.fmax if config.fmax is not None else config.sample_rate / 2
        self.register_buffer("window", torch.hann_window(config.win_length))
        self.register_buffer(
            "filterbank",
            mel_filterbank(config.sample_rate, config.n_fft, config.mel_bins, config.fmin, fmax),
        )

    def forward(self, waveform: Tensor) -> Tensor:
        """Extract log-mel frames from PCM waveforms.

        Args:
            waveform: Float waveform of shape ``(..., samples)`` in [-1, 1].

        Returns:
            Log-mel of shape ``(..., frames, mel_bins)`` with
            ``frames = samples // hop_length + 1`` (center padding; waveforms
            of ``n_fft // 2`` samples or fewer are zero-padded).
        """
        spec = torch.stft(
            center_pad(waveform, self.n_fft),
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window,
            center=False,
            normalized=False,
            onesided=True,
            return_complex=True,
        )
        power = spec.abs().square()
        mel = power.transpose(-1, -2) @ self.filterbank.transpose(0, 1)
        return torch.log(torch.clamp(mel, min=_LOG_FLOOR))
