import math

import numpy as np
import pytest
from numpy.typing import NDArray

from multivoice_audio import (
    AudioError,
    AudioRenderSpec,
    RenderSpecError,
    approximate_loudness_lufs,
    limit_true_peak,
    normalize_loudness,
    render,
    render_stereo,
    resample,
)
from multivoice_audio.limiter import true_peak


def _sine(n: int = 24000, sr: int = 24000, amplitude: float = 0.1) -> NDArray[np.float64]:
    t = np.arange(n, dtype=np.float64) / sr
    return amplitude * np.sin(2.0 * np.pi * 220.0 * t)


def _noise(n: int = 24000, seed: int = 42) -> NDArray[np.float64]:
    return np.random.default_rng(seed).standard_normal(n)


def _rms(audio: NDArray[np.float64]) -> float:
    return float(np.sqrt(np.mean(np.square(audio))))


class TestSpec:
    def test_defaults(self) -> None:
        spec = AudioRenderSpec()
        assert (spec.sample_rate, spec.channels, spec.spatial, spec.bit_depth) == (
            24000,
            1,
            "mono",
            16,
        )

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"sample_rate": 44100},
            {"bit_depth": 32},
            {"channels": 2, "spatial": "mono"},
            {"channels": 1, "spatial": "stereo"},
            {"spatial": "binaural", "channels": 2},
            {"spatial": "surround_5_1", "channels": 6},
        ],
    )
    def test_invalid_specs(self, kwargs: dict[str, object]) -> None:
        with pytest.raises(RenderSpecError):
            AudioRenderSpec(**kwargs)

    def test_phase2_modes_have_clear_message(self) -> None:
        with pytest.raises(RenderSpecError, match="Phase 2"):
            AudioRenderSpec(spatial="binaural", channels=2)


class TestResample:
    def test_upsample_length(self) -> None:
        audio = _noise(24000)
        out = resample(audio, 24000, 48000)
        assert abs(out.shape[0] - 48000) <= 32

    def test_identity(self) -> None:
        audio = _noise(1000)
        out = resample(audio, 24000, 24000)
        np.testing.assert_array_equal(out, audio)
        assert out is not audio

    @pytest.mark.parametrize(("orig", "target"), [(0, 48000), (24000, -1)])
    def test_invalid_rates(self, orig: int, target: int) -> None:
        with pytest.raises(AudioError):
            resample(_noise(100), orig, target)


class TestLoudness:
    def test_normalize_hits_target(self) -> None:
        out = normalize_loudness(_sine(), target_lufs=-16.0)
        assert approximate_loudness_lufs(out) == pytest.approx(-16.0, abs=0.05)

    def test_normalize_respects_peak_ceiling(self) -> None:
        out = normalize_loudness(_sine(), target_lufs=-16.0, true_peak_dbtp=-1.0)
        assert float(np.max(np.abs(out))) <= 10.0 ** (-1.0 / 20.0) + 1e-9

    def test_silence_unchanged(self) -> None:
        silence = np.zeros(1000, dtype=np.float64)
        assert approximate_loudness_lufs(silence) == -math.inf
        np.testing.assert_array_equal(normalize_loudness(silence), silence)

    def test_limiter_reduces_hot_signal(self) -> None:
        hot = np.array([2.0, -2.0, 0.5], dtype=np.float64)
        out = limit_true_peak(hot, ceiling_dbtp=-1.0)
        ceiling = 10.0 ** (-1.0 / 20.0)
        assert float(np.max(np.abs(out))) < float(np.max(np.abs(hot)))
        assert true_peak(out) == pytest.approx(ceiling, rel=1e-9)

    def test_limiter_leaves_quiet_signal(self) -> None:
        quiet = np.array([0.1, -0.2], dtype=np.float64)
        np.testing.assert_array_equal(limit_true_peak(quiet), quiet)

    def test_limiter_detects_inter_sample_peaks(self) -> None:
        audio = np.array([0.0, 0.85, 0.85, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        ceiling = 10.0 ** (-1.0 / 20.0)
        assert float(np.max(np.abs(audio))) < ceiling
        assert true_peak(audio) > ceiling
        out = limit_true_peak(audio, ceiling_dbtp=-1.0)
        assert not np.array_equal(out, audio)
        assert true_peak(out) <= ceiling + 1e-12

    def test_true_peak_preserves_sample_values(self) -> None:
        assert true_peak(np.array([0.5], dtype=np.float64)) == pytest.approx(0.5)
        assert true_peak(np.zeros(0, dtype=np.float64)) == 0.0
        assert true_peak(_sine()) == pytest.approx(0.1, abs=1e-3)


class TestStereo:
    def test_shape_and_difference(self) -> None:
        audio = _noise()
        out = render_stereo(audio, 24000)
        assert out.shape == (audio.size, 2)
        assert not np.array_equal(out[:, 0], out[:, 1])

    def test_mono_compatible_within_1db(self) -> None:
        audio = _noise()
        out = render_stereo(audio, 24000)
        downmix = out.mean(axis=1)
        delta_db = 20.0 * math.log10(_rms(downmix) / _rms(audio))
        assert abs(delta_db) < 1.0

    def test_mono_compatible_for_sine(self) -> None:
        audio = _sine()
        out = render_stereo(audio, 24000)
        downmix = out.mean(axis=1)
        delta_db = 20.0 * math.log10(_rms(downmix) / _rms(audio))
        assert abs(delta_db) < 1.0

    def test_zero_width_is_dual_mono(self) -> None:
        out = render_stereo(_noise(5000), 24000, width=0.0)
        np.testing.assert_array_equal(out[:, 0], out[:, 1])

    def test_rejects_non_mono(self) -> None:
        with pytest.raises(AudioError):
            render_stereo(np.zeros((100, 2), dtype=np.float64), 24000)

    @pytest.mark.parametrize("width", [-0.1, 1.5])
    def test_invalid_width(self, width: float) -> None:
        with pytest.raises(AudioError):
            render_stereo(_noise(1000), 24000, width=width)


class TestRender:
    def test_mono_render(self) -> None:
        spec = AudioRenderSpec()
        out = render(_sine(), 24000, spec)
        assert out.shape == (24000, 1)
        assert approximate_loudness_lufs(out[:, 0]) == pytest.approx(-16.0, abs=0.1)

    def test_stereo_48k_render(self) -> None:
        spec = AudioRenderSpec(sample_rate=48000, channels=2, spatial="stereo", bit_depth=24)
        out = render(_sine(), 24000, spec)
        assert out.shape[1] == 2
        assert abs(out.shape[0] - 48000) <= 32
        downmix = out.mean(axis=1)
        assert approximate_loudness_lufs(downmix) == pytest.approx(-16.0, abs=0.3)

    def test_rejects_non_mono_input(self) -> None:
        with pytest.raises(AudioError):
            render(np.zeros((100, 2), dtype=np.float64), 24000, AudioRenderSpec())
