import numpy as np
import pytest

SR = 16000


def _band_noise(n, seed, rms, sample_rate=SR):
    size = 1
    while size < n:
        size <<= 1
    rng = np.random.default_rng(seed)
    spectrum = np.fft.rfft(rng.standard_normal(size))
    freqs = np.fft.rfftfreq(size, d=1.0 / sample_rate)
    spectrum[(freqs < 300.0) | (freqs > 3400.0)] = 0.0
    audio = np.fft.irfft(spectrum, n=size)[:n]
    current = float(np.sqrt(np.mean(np.square(audio))))
    return audio * (rms / current)


def _white_noise(n, seed, rms):
    rng = np.random.default_rng(seed)
    audio = rng.standard_normal(n)
    current = float(np.sqrt(np.mean(np.square(audio))))
    return audio * (rms / current)


@pytest.fixture
def burst():
    def make(duration_s, seed=0, amplitude=0.2, sample_rate=SR):
        return _band_noise(round(duration_s * sample_rate), seed, amplitude, sample_rate)

    return make


@pytest.fixture
def pause():
    def make(duration_s, seed=0, amplitude=0.001, sample_rate=SR):
        return _white_noise(round(duration_s * sample_rate), seed, amplitude)

    return make


@pytest.fixture
def clean_utterance(burst, pause):
    def make(seed=0, sample_rate=SR):
        return np.concatenate(
            [
                pause(0.15, seed, sample_rate=sample_rate),
                burst(1.7, seed + 1, sample_rate=sample_rate),
                pause(0.15, seed + 2, sample_rate=sample_rate),
            ]
        )

    return make


@pytest.fixture
def two_burst_recording(burst, pause):
    def make(sample_rate=SR):
        return np.concatenate(
            [
                pause(0.3, 10, sample_rate=sample_rate),
                burst(0.8, 11, sample_rate=sample_rate),
                pause(0.4, 12, sample_rate=sample_rate),
                burst(0.6, 13, sample_rate=sample_rate),
                pause(0.3, 14, sample_rate=sample_rate),
            ]
        )

    return make


@pytest.fixture
def white_noise():
    def make(duration_s, seed=0, amplitude=0.05, sample_rate=SR):
        return _white_noise(round(duration_s * sample_rate), seed, amplitude)

    return make
