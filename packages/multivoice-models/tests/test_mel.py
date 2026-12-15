"""Log-mel front end and the debug Griffin-Lim vocoder."""

import pytest

from multivoice_models import ConfigError, FlowConfig

torch = pytest.importorskip("torch")

# Torch-gated imports must follow importorskip so the module skips without torch.
from multivoice_models.flow.mel import (  # noqa: E402
    MelSpectrogram,
    center_pad,
    mel_filterbank,
    mel_frames,
)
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


@pytest.mark.parametrize("samples", [0, 1, 100, 255, 256, 511, 512, 513, 1024])
def test_mel_handles_waveforms_shorter_than_the_padding(samples: int) -> None:
    config = FlowConfig.tiny()
    mel = MelSpectrogram(config)(torch.randn(samples) * 0.1)
    assert mel.shape == (samples // config.hop_length + 1, config.mel_bins)
    assert torch.isfinite(mel).all()


def test_center_pad_matches_torch_stft_for_ordinary_lengths() -> None:
    config = FlowConfig.tiny()
    waveform = torch.randn(3, 4000)
    window = torch.hann_window(config.win_length)
    reference = torch.stft(
        waveform,
        n_fft=config.n_fft,
        hop_length=config.hop_length,
        win_length=config.win_length,
        window=window,
        center=True,
        pad_mode="reflect",
        return_complex=True,
    )
    padded = center_pad(waveform, config.n_fft)
    assert padded.shape == (3, 4000 + config.n_fft)
    ours = torch.stft(
        padded,
        n_fft=config.n_fft,
        hop_length=config.hop_length,
        win_length=config.win_length,
        window=window,
        center=False,
        return_complex=True,
    )
    torch.testing.assert_close(ours, reference)


def test_vocoder_accepts_very_short_mels() -> None:
    config = FlowConfig.tiny()
    vocoder = GriffinLimVocoder(config, iterations=3)
    for frames in (2, 3, 4):
        mel = torch.full((frames, config.mel_bins), -4.0)
        chunk = vocoder.mel_to_audio(mel.tolist())
        assert len(chunk.data) == 2 * (frames - 1) * config.hop_length


def test_filterbank_rejects_empty_or_super_nyquist_bands() -> None:
    with pytest.raises(ConfigError):
        mel_filterbank(24000, 1024, 100, 12000.0, 12000.0)
    with pytest.raises(ConfigError):
        mel_filterbank(24000, 1024, 100, 0.0, 13000.0)
    with pytest.raises(ConfigError):
        mel_filterbank(24000, 1024, 100, 20000.0, 10000.0)
