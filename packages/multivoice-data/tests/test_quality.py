import numpy as np
import pytest

from multivoice_audio import approximate_loudness_lufs
from multivoice_audio.limiter import true_peak
from multivoice_data.errors import DataError
from multivoice_data.quality import (
    QualityPolicy,
    estimate_snr_db,
    evaluate,
    normalize_text,
    prepare_audio,
)

SR = 16000
TEXT = "Салом, ин санҷиши сифати садо аст."


class TestEvaluate:
    def test_clean_audio_accepted(self, clean_utterance):
        result = evaluate(clean_utterance(), SR, TEXT)
        assert result.accepted
        assert result.reasons == ()
        assert result.metrics is not None
        assert result.metrics.snr_db > 30.0
        assert result.metrics.loudness_lufs == pytest.approx(-15.4, abs=1.0)

    def test_short_audio_rejected(self, burst):
        result = evaluate(burst(0.3), SR, TEXT)
        assert not result.accepted
        assert "duration" in result.reasons

    def test_long_audio_rejected(self, burst):
        result = evaluate(burst(31.0), SR, TEXT)
        assert "duration" in result.reasons

    def test_clipped_audio_rejected(self, burst):
        clipped = np.clip(burst(2.0) * 5.0, -1.0, 1.0)
        result = evaluate(clipped, SR, TEXT)
        assert "clipping" in result.reasons
        assert result.metrics.clipping_ratio > 0.1

    def test_quiet_audio_rejected(self, clean_utterance):
        result = evaluate(clean_utterance() * 0.001, SR, TEXT)
        assert "loudness" in result.reasons

    def test_digital_silence_rejected(self):
        result = evaluate(np.zeros(2 * SR), SR, TEXT)
        assert "loudness" in result.reasons
        assert "silence" in result.reasons
        assert result.metrics.loudness_lufs is None

    def test_constant_noise_rejected_by_snr(self, white_noise):
        result = evaluate(white_noise(2.0, seed=20, amplitude=0.05), SR, TEXT)
        assert "snr" in result.reasons
        assert result.metrics.snr_db < 5.0

    def test_misaligned_text_rejected(self, clean_utterance):
        result = evaluate(clean_utterance(), SR, "салом " * 80)
        assert "speech_rate" in result.reasons

    def test_empty_text_rejected(self, clean_utterance):
        result = evaluate(clean_utterance(), SR, "")
        assert "speech_rate" in result.reasons

    def test_wrong_sample_rate_rejected(self, clean_utterance):
        policy = QualityPolicy(sample_rate=24000)
        result = evaluate(clean_utterance(), SR, TEXT, policy)
        assert "sample_rate" in result.reasons

    def test_matching_sample_rate_accepted(self, clean_utterance):
        policy = QualityPolicy(sample_rate=SR)
        assert evaluate(clean_utterance(), SR, TEXT, policy).accepted

    def test_stereo_rejected(self):
        result = evaluate(np.zeros((SR, 2)), SR, TEXT)
        assert result.reasons == ("channels",)
        assert result.metrics is None

    def test_empty_audio_rejected(self):
        result = evaluate(np.zeros(0), SR, TEXT)
        assert result.reasons == ("duration",)
        assert result.metrics is None

    def test_reasons_are_ordered(self, clean_utterance):
        result = evaluate(clean_utterance() * 0.001, SR, "")
        assert result.reasons == ("loudness", "silence", "speech_rate")


class TestSnr:
    def test_burst_over_noise_is_high(self, two_burst_recording):
        assert estimate_snr_db(two_burst_recording(), SR) > 30.0

    def test_constant_noise_is_low(self, white_noise):
        assert estimate_snr_db(white_noise(2.0, seed=20), SR) < 5.0

    def test_too_short_returns_zero(self):
        assert estimate_snr_db(np.zeros(10), SR) == 0.0


class TestPrepareAudio:
    def test_hits_loudness_target(self):
        t = np.arange(SR, dtype=np.float64) / SR
        quiet = 0.05 * np.sin(2.0 * np.pi * 220.0 * t)
        prepared = prepare_audio(quiet, SR, target_sr=24000, target_lufs=-16.0)
        assert prepared.size == 24000
        assert approximate_loudness_lufs(prepared) == pytest.approx(-16.0, abs=0.5)

    def test_true_peak_limited_after_gain(self):
        audio = np.zeros(SR, dtype=np.float64)
        audio[::100] = 0.5
        prepared = prepare_audio(audio, SR, target_sr=24000, target_lufs=-16.0)
        ceiling = 10.0 ** (-1.0 / 20.0)
        assert true_peak(prepared) <= ceiling + 1e-6
        assert true_peak(prepared) == pytest.approx(ceiling, abs=0.05)

    def test_silence_passes_through(self):
        silence = np.zeros(1000)
        prepared = prepare_audio(silence, SR, target_sr=24000)
        assert float(np.max(np.abs(prepared))) == 0.0

    def test_identity_rate(self, burst):
        audio = burst(0.5)
        prepared = prepare_audio(audio, SR, target_sr=SR, target_lufs=-16.0)
        assert prepared.size == audio.size


class TestNormalizeText:
    def test_registered_language_expands(self):
        assert normalize_text("5", "tg") != "5"

    def test_unknown_language_passthrough(self):
        assert normalize_text("Hello world", "xx") == "Hello world"


class TestPolicy:
    @pytest.mark.parametrize(
        "kwargs",
        [
            {"min_duration_s": 5.0, "max_duration_s": 1.0},
            {"max_clipping_ratio": 1.5},
            {"min_loudness_lufs": -5.0, "max_loudness_lufs": -10.0},
            {"min_speech_rate": 40.0, "max_speech_rate": 30.0},
            {"sample_rate": 0},
        ],
    )
    def test_invalid_policies(self, kwargs):
        with pytest.raises(DataError):
            QualityPolicy(**kwargs)
