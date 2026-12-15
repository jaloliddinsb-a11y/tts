import json

import numpy as np
import pytest

from multivoice_recorder.errors import InvalidAudioError
from multivoice_recorder.qc import QCReport, QCThresholds, analyze

SR = 48000


def _sine(seconds: float, amplitude: float, freq: float = 220.0) -> np.ndarray:
    t = np.arange(round(seconds * SR)) / SR
    return amplitude * np.sin(2.0 * np.pi * freq * t)


def _zeros(seconds: float) -> np.ndarray:
    return np.zeros(round(seconds * SR))


def _take(amplitude: float = 0.3, lead: float = 0.1, trail: float = 0.1) -> np.ndarray:
    return np.concatenate([_zeros(lead), _sine(1.0, amplitude), _zeros(trail)])


def _check(report: QCReport, name: str) -> str:
    return next(check.status for check in report.checks if check.name == name)


def test_clean_take_passes() -> None:
    report = analyze(_take(), SR, 24, 1)
    assert report.status == "pass"
    assert report.clipping_count == 0
    assert report.peak_dbfs == pytest.approx(-10.46, abs=0.1)
    assert report.snr_db is not None
    assert report.snr_db > 40.0
    assert report.noise_source == "edges"


def test_every_check_is_bilingual() -> None:
    report = analyze(_take(), SR, 24, 1)
    assert all(check.detail and check.detail_ru for check in report.checks)
    bad = analyze(_take(amplitude=1.0), SR, 24, 1)
    assert all(check.detail_ru for check in bad.checks)
    assert any("клиппинг" in check.detail_ru for check in bad.checks)


def test_clipping_fails() -> None:
    report = analyze(_take(amplitude=1.0), SR, 24, 1)
    assert report.clipping_count > 0
    assert report.clipping_ratio > 0.0
    assert _check(report, "clipping") == "fail"
    assert report.status == "fail"


def test_clipping_on_one_stereo_channel_is_detected() -> None:
    left = _take(amplitude=1.0)
    right = _take(amplitude=0.1)
    report = analyze(np.column_stack([left, right]), SR, 24, 2, QCThresholds(channels=2))
    assert _check(report, "clipping") == "fail"


def test_too_quiet_fails() -> None:
    report = analyze(_take(amplitude=0.001), SR, 24, 1)
    assert _check(report, "level") == "fail"
    assert report.status == "fail"


def test_too_loud_peak_fails() -> None:
    report = analyze(_take(amplitude=0.95), SR, 24, 1)
    assert report.clipping_count == 0
    assert _check(report, "peak") == "fail"


def test_dc_offset_warns() -> None:
    samples = np.concatenate([_zeros(0.1), _sine(1.0, 0.3) + 0.05, _zeros(0.1)])
    report = analyze(samples, SR, 24, 1)
    assert _check(report, "dc_offset") == "warn"
    assert report.dc_offset > 0.01


def test_format_fail_on_rate_and_channels() -> None:
    mono = _take()
    report = analyze(np.column_stack([mono, mono]), 44100, 24, 2, QCThresholds())
    assert _check(report, "format") == "fail"
    assert report.status == "fail"


def test_unknown_bit_depth_is_reported_not_failed() -> None:
    report = analyze(_take(), SR, None, 1)
    fmt = next(check for check in report.checks if check.name == "format")
    assert fmt.status == "pass"
    assert "not verified" in fmt.detail


def test_wrong_bit_depth_fails() -> None:
    assert _check(analyze(_take(), SR, 16, 1), "format") == "fail"


def test_leading_silence_warns_when_too_long() -> None:
    report = analyze(_take(lead=2.0), SR, 24, 1)
    assert _check(report, "leading_silence") == "warn"
    assert report.leading_silence_s == pytest.approx(2.0, abs=0.05)


def test_custom_thresholds() -> None:
    report = analyze(_take(), SR, 24, 1, QCThresholds(min_snr_db=300.0))
    assert _check(report, "snr") == "warn"


def test_stereo_input() -> None:
    mono = _take()
    stereo = np.column_stack([mono, mono])
    report = analyze(stereo, SR, 24, 2, QCThresholds(channels=2))
    assert report.peak_dbfs == pytest.approx(-10.46, abs=0.1)


# --- review M6: noise floor, partial frames, margins ----------------------


def test_long_tone_with_short_digital_silence_edges() -> None:
    """Review case: 10 s tone, 200 ms digital silence each side."""
    samples = np.concatenate([_zeros(0.2), _sine(10.0, 0.3), _zeros(0.2)])
    report = analyze(samples, SR, 24, 1)
    assert report.noise_source == "edges"
    assert report.noise_floor_dbfs == pytest.approx(-200.0)
    assert report.snr_db is not None
    assert report.snr_db > 100.0
    assert report.leading_silence_s == pytest.approx(0.2, abs=0.001)
    assert report.trailing_silence_s == pytest.approx(0.2, abs=0.001)
    assert report.status == "pass"


def test_ten_ms_active_tail_is_not_counted_as_silence() -> None:
    """Review case: 1 s tone, 2 s silence, 10 ms active ending (partial last frame)."""
    samples = np.concatenate([_zeros(0.1), _sine(1.0, 0.3), _zeros(2.0), _sine(0.01, 0.3)])
    report = analyze(samples, SR, 24, 1)
    assert report.trailing_silence_s == pytest.approx(0.0, abs=0.001)
    assert _check(report, "trailing_silence") == "fail"
    assert report.status == "fail"


def test_partial_last_frame_has_its_real_duration() -> None:
    samples = np.concatenate([_zeros(0.1), _sine(1.0, 0.3), _zeros(0.115)])
    report = analyze(samples, SR, 24, 1)
    assert report.trailing_silence_s == pytest.approx(0.115, abs=0.001)


def test_continuous_speech_without_margins_fails_margins_and_noise_unknown() -> None:
    report = analyze(_sine(5.0, 0.3), SR, 24, 1)
    assert report.noise_source == "insufficient"
    assert report.noise_floor_dbfs is None
    assert report.snr_db is None
    assert _check(report, "snr") == "warn"
    assert _check(report, "leading_silence") == "fail"
    assert _check(report, "trailing_silence") == "fail"


def test_short_margins_fail_and_are_configurable() -> None:
    samples = np.concatenate([_zeros(0.02), _sine(1.0, 0.3), _zeros(0.04), _zeros(0.0)])
    assert _check(analyze(samples, SR, 24, 1), "leading_silence") == "fail"
    relaxed = QCThresholds(min_leading_silence_s=0.0, min_trailing_silence_s=0.0)
    report = analyze(samples, SR, 24, 1, relaxed)
    assert _check(report, "leading_silence") == "pass"
    assert _check(report, "trailing_silence") == "pass"
    strict = QCThresholds(min_trailing_silence_s=0.5)
    assert _check(analyze(_take(trail=0.3), SR, 24, 1, strict), "trailing_silence") == "fail"


def test_noise_floor_from_pauses_when_edges_are_noisy() -> None:
    rng = np.random.default_rng(7)
    noise = rng.normal(0.0, 0.01, 3 * SR)  # about -40 dBFS everywhere
    burst = np.concatenate([_sine(0.5, 0.3), _zeros(0.5), _sine(0.5, 0.3)])
    samples = noise[: burst.size] + burst
    report = analyze(samples, SR, 24, 1)
    assert report.noise_source == "quiet_frames"
    assert report.noise_floor_dbfs == pytest.approx(-40.0, abs=1.5)
    assert report.snr_db == pytest.approx(25.0, abs=3.0)


def test_sub_frame_take_has_no_negative_silence() -> None:
    report = analyze(_sine(0.01, 0.3), SR, 24, 1)
    assert report.leading_silence_s >= 0.0
    assert report.trailing_silence_s >= 0.0


def test_digital_silence_has_no_speech() -> None:
    report = analyze(_zeros(1.0), SR, 24, 1)
    assert _check(report, "speech") == "fail"
    assert _check(report, "level") == "fail"
    assert report.status == "fail"


# --- review M7: invalid input ----------------------------------------------


def test_nan_sample_is_rejected() -> None:
    samples = _take()
    samples[12345] = np.nan
    with pytest.raises(InvalidAudioError, match="NaN"):
        analyze(samples, SR, 24, 1)


def test_infinite_sample_is_rejected() -> None:
    samples = _take()
    samples[10] = np.inf
    with pytest.raises(InvalidAudioError):
        analyze(samples, SR, 24, 1)


def test_empty_samples_are_rejected() -> None:
    with pytest.raises(InvalidAudioError, match="empty"):
        analyze(np.zeros(0, dtype=np.float64), SR, 24, 1)


@pytest.mark.parametrize(
    ("samples", "rate", "channels"),
    [
        (np.zeros((10, 2, 2)), SR, 1),
        (np.zeros((100, 2)), SR, 1),
        (np.zeros(100), SR, 2),
        (np.zeros(100), 0, 1),
        (np.zeros(100), SR, 0),
        (np.zeros(100, dtype=np.int16), SR, 1),
    ],
)
def test_invalid_format_is_rejected(samples: np.ndarray, rate: int, channels: int) -> None:
    with pytest.raises(InvalidAudioError):
        analyze(samples, rate, 24, channels)


def test_to_dict_is_strict_json() -> None:
    for samples in (_take(), _sine(2.0, 0.3)):  # the second has no noise estimate
        report = analyze(samples, SR, 24, 1)
        payload = json.loads(json.dumps(report.to_dict(), allow_nan=False))
        assert payload["status"] == report.status
        assert len(payload["checks"]) == len(report.checks)
        assert all("detail_ru" in check for check in payload["checks"])
