import importlib.util
import sys
import types

import numpy as np
import pytest

from multivoice_data.errors import DataError, OptionalDependencyError
from multivoice_data.quality import estimate_snr_db
from multivoice_data.vad import EnergyVad, SileroVad, VadConfig, segment

SR = 16000


class TestEnergyVad:
    def test_finds_bursts_within_tolerance(self, two_burst_recording):
        audio = two_burst_recording()
        intervals = EnergyVad().speech_intervals(audio, SR)
        assert len(intervals) == 2
        assert abs(intervals[0].start_s - 0.3) <= 0.08
        assert abs(intervals[0].end_s - 1.1) <= 0.08
        assert abs(intervals[1].start_s - 1.5) <= 0.08
        assert abs(intervals[1].end_s - 2.1) <= 0.08

    def test_silence_yields_nothing(self, pause):
        assert EnergyVad().speech_intervals(pause(1.0), SR) == []

    def test_loud_white_noise_is_not_speech(self, white_noise):
        audio = white_noise(2.0, seed=30, amplitude=0.2)
        assert EnergyVad().speech_intervals(audio, SR) == []

    def test_tone_is_detected(self):
        t = np.arange(SR, dtype=np.float64) / SR
        tone = 0.2 * np.sin(2.0 * np.pi * 220.0 * t)
        intervals = EnergyVad().speech_intervals(tone, SR)
        assert len(intervals) == 1
        assert intervals[0].start_s <= 0.05
        assert intervals[0].end_s >= 0.95

    def test_min_duration_tone_kept(self):
        t = np.arange(round(0.25 * SR), dtype=np.float64) / SR
        tone = 0.2 * np.sin(2.0 * np.pi * 220.0 * t)
        intervals = EnergyVad().speech_intervals(tone, SR)
        assert len(intervals) == 1

    def test_short_tone_with_trailing_silence_rejected(self, pause):
        t = np.arange(round(0.1 * SR), dtype=np.float64) / SR
        tone = 0.2 * np.sin(2.0 * np.pi * 220.0 * t)
        audio = np.concatenate([tone, pause(0.17, 5)])
        assert EnergyVad().speech_intervals(audio, SR) == []

    def test_tone_at_end_of_recording_kept(self, pause):
        t = np.arange(round(0.25 * SR), dtype=np.float64) / SR
        tone = 0.2 * np.sin(2.0 * np.pi * 220.0 * t)
        audio = np.concatenate([pause(0.3, 5), tone])
        intervals = EnergyVad().speech_intervals(audio, SR)
        assert len(intervals) == 1
        assert intervals[0].end_s == pytest.approx(0.55, abs=0.03)

    def test_hysteresis_sustains_through_mid_level(self, burst, pause):
        loud = burst(0.4, 1, amplitude=0.2)
        mid = burst(0.4, 2, amplitude=0.006)
        audio = np.concatenate([pause(0.2, 3), loud, mid, pause(0.3, 4)])
        intervals = EnergyVad().speech_intervals(audio, SR)
        assert len(intervals) == 1
        assert intervals[0].start_s <= 0.25
        assert intervals[0].end_s >= 0.95

    def test_short_audio_yields_nothing(self, burst):
        assert EnergyVad().speech_intervals(burst(0.005), SR) == []

    def test_non_mono_raises(self):
        with pytest.raises(DataError):
            EnergyVad().speech_intervals(np.zeros((100, 2)), SR)

    def test_invalid_sample_rate_raises(self, burst):
        with pytest.raises(DataError):
            EnergyVad().speech_intervals(burst(0.5), 0)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"onset_db": -50.0, "offset_db": -40.0},
            {"flatness_max": 0.0},
            {"hop_ms": 30.0, "frame_ms": 20.0},
            {"min_silence_ms": 0.0},
            {"padding_ms": -1.0},
        ],
    )
    def test_invalid_config(self, kwargs):
        with pytest.raises(DataError):
            VadConfig(**kwargs)


class TestSegment:
    def test_merges_adjacent_bursts(self, two_burst_recording):
        segments = segment(two_burst_recording(), SR)
        assert len(segments) == 1
        assert segments[0].start_s == pytest.approx(0.0, abs=0.05)
        assert segments[0].end_s == pytest.approx(2.4, abs=0.05)
        assert segments[0].audio.size > 0

    def test_keeps_noise_context_for_snr(self, burst, pause):
        audio = np.concatenate([pause(0.3, 1), burst(1.7, 2), pause(0.3, 3)])
        segments = segment(audio, SR)
        assert len(segments) == 1
        assert segments[0].start_s == pytest.approx(0.0, abs=0.05)
        assert segments[0].end_s == pytest.approx(2.3, abs=0.05)
        assert estimate_snr_db(segments[0].audio, SR) > 15.0

    def test_no_noise_context_when_disabled(self, burst, pause):
        audio = np.concatenate([pause(0.3, 1), burst(1.7, 2), pause(0.3, 3)])
        segments = segment(audio, SR, noise_context_s=0.0)
        assert len(segments) == 1
        assert segments[0].start_s > 0.1
        assert segments[0].end_s < 2.2

    def test_respects_max_duration(self, two_burst_recording):
        segments = segment(two_burst_recording(), SR, min_duration_s=0.5, max_duration_s=1.0)
        assert len(segments) == 2
        for piece in segments:
            duration = piece.end_s - piece.start_s
            assert 0.5 <= duration <= 1.0 + 1e-9
            assert piece.audio.size == round(duration * SR)

    def test_hard_splits_long_span(self, burst, pause):
        audio = np.concatenate([pause(0.1, 1), burst(4.0, 2), pause(0.1, 3)])
        segments = segment(audio, SR, min_duration_s=1.0, max_duration_s=1.5)
        assert len(segments) == 3
        for piece in segments:
            duration = piece.end_s - piece.start_s
            assert 1.0 <= duration <= 1.5 + 1e-9

    def test_drops_short_spans(self, burst):
        assert segment(burst(0.3), SR) == []

    def test_invalid_bounds(self, burst):
        with pytest.raises(DataError):
            segment(burst(1.0), SR, min_duration_s=2.0, max_duration_s=1.0)

    def test_custom_detector_is_used(self, two_burst_recording):
        class NoSpeech:
            def speech_intervals(self, audio, sample_rate):
                return []

        assert segment(two_burst_recording(), SR, vad=NoSpeech()) == []


class _FakeSessionOptions:
    inter_op_num_threads = 1
    intra_op_num_threads = 1


class _FakeSession:
    def __init__(self, path, sess_options=None, providers=None):
        self.path = path

    def run(self, output_names, inputs):
        chunk = inputs["input"]
        rms = float(np.sqrt(np.mean(np.square(chunk))))
        prob = 1.0 if rms > 0.01 else 0.0
        state = np.zeros((2, 1, 128), dtype=np.float32)
        return [np.array([[prob]], dtype=np.float32), state]


@pytest.fixture
def fake_onnxruntime(monkeypatch):
    module = types.ModuleType("onnxruntime")
    module.SessionOptions = _FakeSessionOptions
    module.InferenceSession = _FakeSession
    monkeypatch.setitem(sys.modules, "onnxruntime", module)
    return module


class TestSileroVad:
    def test_finds_bursts_with_fake_session(self, two_burst_recording, fake_onnxruntime, tmp_path):
        detector = SileroVad(tmp_path / "model.onnx")
        intervals = detector.speech_intervals(two_burst_recording(), SR)
        assert len(intervals) == 2
        assert abs(intervals[0].start_s - 0.3) <= 0.12
        assert abs(intervals[0].end_s - 1.1) <= 0.12
        assert abs(intervals[1].start_s - 1.5) <= 0.12
        assert abs(intervals[1].end_s - 2.1) <= 0.12

    def test_silence_yields_nothing(self, pause, fake_onnxruntime, tmp_path):
        detector = SileroVad(tmp_path / "model.onnx")
        assert detector.speech_intervals(pause(1.0), SR) == []

    def test_invalid_threshold(self, fake_onnxruntime, tmp_path):
        with pytest.raises(DataError):
            SileroVad(tmp_path / "model.onnx", threshold=0.0)

    @pytest.mark.skipif(
        importlib.util.find_spec("onnxruntime") is not None,
        reason="onnxruntime installed; missing-extra path not reachable",
    )
    def test_missing_extra_raises(self, tmp_path):
        with pytest.raises(OptionalDependencyError):
            SileroVad(tmp_path / "model.onnx")
