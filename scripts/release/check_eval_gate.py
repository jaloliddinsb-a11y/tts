"""Eval gate for model releases.

Reads an eval report (release/eval.json) and enforces the initial
release targets from docs/reference/evaluation.md. Exit code 0 means
the gate passed; 1 means a failure or an invalid report.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

MAX_CER_OVERALL = 0.10
MAX_CER_CATEGORY = 0.20
MIN_SECS = 0.65
MIN_MOS = 3.8
MIN_SMOS = 3.5
MAX_RTF = 0.5
MAX_FIRST_AUDIO_P95_MS = 400.0

_REQUIRED_KEYS = (
    "cer_overall",
    "cer_by_category",
    "secs",
    "mos",
    "smos",
    "rtf",
    "first_audio_p95_ms",
    "watermark_detected",
)


def check_eval_gate(report: dict[str, Any]) -> list[str]:
    """Check an eval report against the release gates.

    Args:
        report: Parsed eval.json with cer_overall, cer_by_category,
            secs, mos, smos, rtf, first_audio_p95_ms, watermark_detected.

    Returns:
        Failure descriptions; an empty list means the gate passed.
    """
    failures: list[str] = []
    for key in _REQUIRED_KEYS:
        if key not in report:
            failures.append(f"missing required metric: {key}")
    if failures:
        return failures
    cer = float(report["cer_overall"])
    if cer > MAX_CER_OVERALL:
        failures.append(f"CER overall {cer} > {MAX_CER_OVERALL}")
    categories = report["cer_by_category"]
    if not isinstance(categories, dict):
        failures.append("cer_by_category must be a JSON object")
    else:
        for name, value in categories.items():
            if float(value) > MAX_CER_CATEGORY:
                failures.append(f"CER category {name!r} {value} > {MAX_CER_CATEGORY}")
    if float(report["secs"]) < MIN_SECS:
        failures.append(f"SECS {report['secs']} < {MIN_SECS}")
    if float(report["mos"]) < MIN_MOS:
        failures.append(f"human MOS {report['mos']} < {MIN_MOS}")
    if float(report["smos"]) < MIN_SMOS:
        failures.append(f"human SMOS {report['smos']} < {MIN_SMOS}")
    if float(report["rtf"]) > MAX_RTF:
        failures.append(f"RTF {report['rtf']} > {MAX_RTF}")
    if float(report["first_audio_p95_ms"]) > MAX_FIRST_AUDIO_P95_MS:
        failures.append(
            f"first audio p95 {report['first_audio_p95_ms']} ms > {MAX_FIRST_AUDIO_P95_MS} ms"
        )
    if report["watermark_detected"] is not True:
        failures.append("watermark must be detected on 100% of sampled outputs")
    return failures


def main(argv: list[str] | None = None) -> int:
    """Run the eval gate against a report file."""
    parser = argparse.ArgumentParser(description="MultiVoice model release eval gate")
    parser.add_argument("--report", type=Path, default=Path("release/eval.json"))
    args = parser.parse_args(argv)
    try:
        report = json.loads(args.report.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        sys.stderr.write(f"cannot read eval report {args.report}: {exc}\n")
        return 1
    if not isinstance(report, dict):
        sys.stderr.write("eval report must be a JSON object\n")
        return 1
    try:
        failures = check_eval_gate(report)
    except (TypeError, ValueError) as exc:
        sys.stderr.write(f"invalid eval report: {exc}\n")
        return 1
    if failures:
        for failure in failures:
            sys.stderr.write(f"eval gate failed: {failure}\n")
        return 1
    sys.stdout.write("eval gate passed\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
