import json
from pathlib import Path
from typing import Any

import pytest

from scripts.release.check_eval_gate import check_eval_gate, main

PASSING_REPORT: dict[str, Any] = {
    "cer_overall": 0.08,
    "cer_by_category": {"numbers": 0.12, "names": 0.15, "loanwords": 0.1},
    "secs": 0.7,
    "mos": 4.0,
    "smos": 3.8,
    "rtf": 0.3,
    "first_audio_p95_ms": 350,
    "watermark_detected": True,
}


def test_passing_report() -> None:
    assert check_eval_gate(PASSING_REPORT) == []


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("cer_overall", 0.11),
        ("secs", 0.6),
        ("mos", 3.7),
        ("smos", 3.4),
        ("rtf", 0.6),
        ("first_audio_p95_ms", 450),
        ("watermark_detected", False),
    ],
)
def test_failing_metrics(key: str, value: Any) -> None:
    report = {**PASSING_REPORT, key: value}
    assert check_eval_gate(report)


def test_failing_category() -> None:
    report = {**PASSING_REPORT, "cer_by_category": {"numbers": 0.21}}
    failures = check_eval_gate(report)
    assert len(failures) == 1
    assert "numbers" in failures[0]


def test_missing_metric() -> None:
    report = {key: value for key, value in PASSING_REPORT.items() if key != "mos"}
    failures = check_eval_gate(report)
    assert failures == ["missing required metric: mos"]


def _write_report(tmp_path: Path, report: Any) -> Path:
    path = tmp_path / "eval.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    return path


def test_main_passes(tmp_path: Path) -> None:
    path = _write_report(tmp_path, PASSING_REPORT)
    assert main(["--report", str(path)]) == 0


def test_main_fails(tmp_path: Path) -> None:
    path = _write_report(tmp_path, {**PASSING_REPORT, "mos": 2.0})
    assert main(["--report", str(path)]) == 1


def test_main_missing_file(tmp_path: Path) -> None:
    assert main(["--report", str(tmp_path / "absent.json")]) == 1


def test_main_invalid_json(tmp_path: Path) -> None:
    path = tmp_path / "eval.json"
    path.write_text("{not json", encoding="utf-8")
    assert main(["--report", str(path)]) == 1


def test_main_non_object_report(tmp_path: Path) -> None:
    path = _write_report(tmp_path, [1, 2, 3])
    assert main(["--report", str(path)]) == 1


def test_main_invalid_metric_type(tmp_path: Path) -> None:
    path = _write_report(tmp_path, {**PASSING_REPORT, "mos": "great"})
    assert main(["--report", str(path)]) == 1
