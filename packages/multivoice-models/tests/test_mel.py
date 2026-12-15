"""Log-mel front end and the debug Griffin-Lim vocoder."""

import pytest

from multivoice_models import FlowConfig

torch = pytest.importorskip("torch")

# Torch-gated imports must follow importorskip so the module skips without torch.
from multivoice_models.flow.mel import MelSpectrogram, mel_filterbank, mel_frames  # noqa: E402
from multivoice_models.flow.vocoder import GriffinLimVocoder  # noqa: E402


def test_mel_shape_and_finite() -> None:
    config = FlowConfig.tiny()
    extractor = MelSpectrogram(config)
    waveform = torch.randn(2, 24000)
    mel = extractor(waveform)
    assert mel.shape == (2, 24000 // config.hop_length + 1, config.mel_bins)
    assert torch.isfinite(mel).all()


def test_mel_frames_helper() -> None:
    assert mel_frames(24000, 256) == 94
    assert mel_frames(0, 256) == 1


def test_filterbank_shape() -> None:
    fb = mel_filterbank(24000, 1024, 100, 0.0, 12000.0)
    assert fb.shape == (100, 513)
    assert (fb >= 0).all()


def test_griffin_lim_round_trip_shape() -> None:
    config = FlowConfig.tiny()
    extractor = MelSpectrogram(config)
    t = torch.arange(24000, dtype=torch.float32) / 24000.0
    mel = extractor(0.3 * torch.sin(2.0 * torch.pi * 220.0 * t))
    vocoder = GriffinLimVocoder(config, iterations=8)
    chunk = vocoder.mel_to_audio(mel.tolist())
    assert chunk.sample_rate == 24000
    assert chunk.channels == 1
    expected_samples = (mel.shape[0] - 1) * config.hop_length
    assert len(chunk.data) == 2 * expected_samples
    again = vocoder.mel_to_audio(mel.tolist())
    assert chunk.data == again.data
