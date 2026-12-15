import json

import numpy as np
import pytest

from multivoice_recorder.qc import QCReport, QCThresholds, analyze

SR = 48000


def _sine(seconds: float, amplitude: float, freq: float = 220.0) -> np.ndarray:
    t = np.arange(int(seconds * SR)) / SR
    return amplitude * np.sin(2.0 * np.pi * freq * t)


def _take(amplitude: float = 0.3, lead: float = 0.1, trail: float = 0.1) -> np.ndarray:
    return np.concatenate(
        [np.zeros(int(lead * SR)), _sine(1.0, amplitude), np.zeros(int(trail * SR))]
    )


def _check(report: QCReport, name: str) -> str:
    return next(check.status for check in report.checks if check.name == name)


def test_clean_take_passes() -> None:
    report = analyze(_take(), SR, 24, 1)
    assert report.status == "pass"
    assert report.clipping_count == 0
    assert report.peak_dbfs == pytest.approx(-10.46, abs=0.1)
    assert report.snr_db > 40.0


def test_clipping_fails() -> None:
    report = analyze(_take(amplitude=1.0), SR, 24, 1)
    assert report.clipping_count > 0
    assert report.clipping_ratio > 0.0
    assert _check(report, "clipping") == "fail"
    assert report.status == "fail"


def test_too_quiet_fails() -> None:
    report = analyze(_take(amplitude=0.001), SR, 24, 1)
    assert _check(report, "level") == "fail"
    assert report.status == "fail"


def test_too_loud_peak_fails() -> None:
    report = analyze(_take(amplitude=0.95), SR, 24, 1)
    assert report.clipping_count == 0
    assert _check(report, "peak") == "fail"


def test_dc_offset_warns() -> None:
    samples = np.concatenate(
        [np.zeros(int(0.1 * SR)), _sine(1.0, 0.3) + 0.05, np.zeros(int(0.1 * SR))]
    )
    report = analyze(samples, SR, 24, 1)
    assert _check(report, "dc_offset") == "warn"
    assert report.dc_offset > 0.01


def test_format_fail() -> None:
    report = analyze(_take(), 44100, 16, 2)
    assert _check(report, "format") == "fail"
    assert report.status == "fail"


def test_leading_silence_warns() -> None:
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


def test_sub_frame_take_has_no_negative_silence() -> None:
    report = analyze(_sine(0.01, 0.3), SR, 24, 1)
    assert report.leading_silence_s >= 0.0
    assert report.trailing_silence_s >= 0.0


def test_empty_samples() -> None:
    report = analyze(np.zeros(0, dtype=np.float64), SR, 24, 1)
    assert report.clipping_count == 0
    assert report.status == "fail"


def test_to_dict_is_json_serializable() -> None:
    report = analyze(_take(), SR, 24, 1)
    payload = json.loads(json.dumps(report.to_dict()))
    assert payload["status"] == "pass"
    assert len(payload["checks"]) == len(report.checks)
