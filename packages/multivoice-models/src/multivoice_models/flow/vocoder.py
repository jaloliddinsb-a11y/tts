"""Griffin-Lim mel inversion for debugging only.

Requires the ``train`` extra (torch). This is NOT the shared Vocos-style
vocoder of the production stack (docs/explanation/models.md); it exists
so the training skeleton can be listened to end to end without a trained
vocoder. Audio quality is poor by construction and must never be used
for releases or evaluation.
"""

import math
from collections.abc import Sequence

import torch

from multivoice_models.base import AudioChunk
from multivoice_models.errors import ConfigError, DataError
from multivoice_models.flow.config import FlowConfig
from multivoice_models.flow.mel import center_pad, mel_filterbank


class GriffinLimVocoder:
    """Debug-only Griffin-Lim decoder implementing the ``Vocoder`` protocol.

    Log-mel frames are mapped back to a power spectrogram through the
    pseudo-inverse of the mel filterbank, then to waveform by iterative
    phase estimation. The initial phase is seeded, so output is
    deterministic for a given input.
    """

    def __init__(self, config: FlowConfig, iterations: int = 32) -> None:
        """Build the inverse filterbank and analysis window.

        Args:
            config: Flow config whose mel front end is inverted.
            iterations: Griffin-Lim phase refinement iterations.

        Raises:
            ConfigError: If iterations is not positive.
        """
        if iterations < 1:
            raise ConfigError("iterations must be at least 1")
        self._config = config
        self._iterations = iterations
        fmax = config.fmax if config.fmax is not None else config.sample_rate / 2
        filterbank = mel_filterbank(
            config.sample_rate,
            config.n_fft,
            config.mel_bins,
            config.fmin,
            fmax,
        )
        self._inverse = torch.linalg.pinv(filterbank)
        self._window = torch.hann_window(config.win_length)

    def mel_to_audio(self, mel: Sequence[Sequence[float]], sample_rate: int = 24000) -> AudioChunk:
        """Decode log-mel frames (frames x bins) into a debug PCM16 chunk.

        Args:
            mel: Log-mel spectrogram as nested sequences, frames x mel_bins.
            sample_rate: Must equal the config's sample rate.

        Returns:
            One mono ``AudioChunk`` of little-endian signed 16-bit PCM.

        Raises:
            ConfigError: If the sample rate does not match the config.
            DataError: If the mel shape is invalid or too short to invert.
        """
        if sample_rate != self._config.sample_rate:
            raise ConfigError("sample_rate does not match the mel front end config")
        frames = torch.tensor(mel, dtype=torch.float32)
        if frames.ndim != 2 or frames.shape[1] != self._config.mel_bins:
            raise DataError("mel must have shape (frames, mel_bins)")
        if frames.shape[0] < 2:
            raise DataError("mel needs at least two frames to invert")
        cfg = self._config
        n_samples = (frames.shape[0] - 1) * cfg.hop_length
        power = torch.exp(frames) @ self._inverse.transpose(0, 1)
        magnitude = power.clamp(min=0.0).sqrt().transpose(0, 1)
        generator = torch.Generator().manual_seed(0)
        phase = torch.rand(magnitude.shape, generator=generator) * (2.0 * math.pi)
        spec = torch.polar(magnitude, phase)
        for _ in range(self._iterations):
            wav = torch.istft(
                spec,
                n_fft=cfg.n_fft,
                hop_length=cfg.hop_length,
                win_length=cfg.win_length,
                window=self._window,
                center=True,
                length=n_samples,
            )
            rebuilt = torch.stft(
                center_pad(wav, cfg.n_fft),
                n_fft=cfg.n_fft,
                hop_length=cfg.hop_length,
                win_length=cfg.win_length,
                window=self._window,
                center=False,
                return_complex=True,
            )
            spec = torch.polar(magnitude, rebuilt.angle())
        wav = torch.istft(
            spec,
            n_fft=cfg.n_fft,
            hop_length=cfg.hop_length,
            win_length=cfg.win_length,
            window=self._window,
            center=True,
            length=n_samples,
        )
        pcm = (wav.clamp(-1.0, 1.0) * 32767.0).round().to(torch.int16)
        data = pcm.numpy().astype("<i2").tobytes()
        return AudioChunk(seq=0, data=data, sample_rate=sample_rate)
