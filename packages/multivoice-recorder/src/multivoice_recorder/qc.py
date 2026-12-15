"""Audio quality checks for recorded takes (pure numpy).

Every check returns pass / warn / fail with a short detail string. The
defaults in :class:`QCThresholds` are recommendations for professional
speech recording, not physical limits: peaks are staged at -12…-6 dBFS
to leave headroom, clipping at or above -0.1 dBFS is rejected, and the
noise floor is estimated from the quietest 20 ms frames (leading and
trailing silence and inter-word pauses). Levels are reported in dBFS
relative to full scale; a -200 dBFS floor stands in for digital silence
so reports stay finite and JSON-serializable.
"""

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

Status = Literal["pass", "warn", "fail"]

_DBFS_FLOOR = 1e-10
_FRAME_SECONDS = 0.02
_NOISE_PERCENTILE = 10.0


@dataclass(frozen=True)
class QCThresholds:
    """Quality thresholds and the session format spec.

    Attributes:
        clip_dbfs: Samples at or above this level count as clipped; any
            clipping fails the take (default -0.1 dBFS, just below full
            scale).
        peak_min_dbfs: Lower bound of the recommended peak window
            (default -12 dBFS); quieter peaks warn.
        peak_max_dbfs: Upper bound of the recommended peak window
            (default -6 dBFS); hotter peaks warn.
        too_loud_peak_dbfs: Peaks at or above this level fail
            (default -1 dBFS, dangerously close to clipping).
        too_quiet_rms_dbfs: Takes quieter than this RMS fail
            (default -35 dBFS, buried in the noise floor).
        min_snr_db: Signal-to-noise ratio below this warns
            (default 20 dB, a common minimum for clean speech).
        max_dc_offset: Absolute mean sample above this warns
            (default 0.01, about -40 dBFS of DC).
        silence_dbfs: Frames below this RMS count as silence
            (default -45 dBFS).
        max_leading_silence_s: Leading silence longer than this warns
            (default 1.0 s).
        max_trailing_silence_s: Trailing silence longer than this warns
            (default 1.5 s).
        sample_rate: Required sample rate in Hz (default 48000).
        bit_depth: Required bit depth (default 24).
        channels: Required channel count (default 1, mono).
    """

    clip_dbfs: float = -0.1
    peak_min_dbfs: float = -12.0
    peak_max_dbfs: float = -6.0
    too_loud_peak_dbfs: float = -1.0
    too_quiet_rms_dbfs: float = -35.0
    min_snr_db: float = 20.0
    max_dc_offset: float = 0.01
    silence_dbfs: float = -45.0
    max_leading_silence_s: float = 1.0
    max_trailing_silence_s: float = 1.5
    sample_rate: int = 48000
    bit_depth: int = 24
    channels: int = 1


@dataclass(frozen=True)
class CheckResult:
    """Outcome of one quality check.

    Attributes:
        name: Stable check identifier.
        status: pass, warn, or fail.
        detail: Human-readable explanation with the measured value.
    """

    name: str
    status: Status
    detail: str


@dataclass(frozen=True)
class QCReport:
    """Aggregated quality report for one take.

    Attributes:
        checks: Individual check results in evaluation order.
        peak_dbfs: Peak sample level in dBFS.
        rms_dbfs: Overall RMS level in dBFS.
        noise_floor_dbfs: Estimated noise floor in dBFS.
        snr_db: Estimated signal-to-noise ratio (RMS minus noise floor).
        clipping_count: Number of samples at or above the clip level.
        clipping_ratio: Clipped samples as a fraction of all samples.
        leading_silence_s: Silence before the first active frame, seconds.
        trailing_silence_s: Silence after the last active frame, seconds.
        dc_offset: Absolute mean sample (DC component).
    """

    checks: list[CheckResult]
    peak_dbfs: float
    rms_dbfs: float
    noise_floor_dbfs: float
    snr_db: float
    clipping_count: int
    clipping_ratio: float
    leading_silence_s: float
    trailing_silence_s: float
    dc_offset: float

    @property
    def status(self) -> Status:
        """Worst status across all checks (fail > warn > pass)."""
        statuses = {check.status for check in self.checks}
        if "fail" in statuses:
            return "fail"
        if "warn" in statuses:
            return "warn"
        return "pass"

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable representation for the take sidecar."""
        return {
            "status": self.status,
            "peak_dbfs": self.peak_dbfs,
            "rms_dbfs": self.rms_dbfs,
            "noise_floor_dbfs": self.noise_floor_dbfs,
            "snr_db": self.snr_db,
            "clipping_count": self.clipping_count,
            "clipping_ratio": self.clipping_ratio,
            "leading_silence_s": self.leading_silence_s,
            "trailing_silence_s": self.trailing_silence_s,
            "dc_offset": self.dc_offset,
            "checks": [
                {"name": check.name, "status": check.status, "detail": check.detail}
                for check in self.checks
            ],
        }


def _dbfs(value: float) -> float:
    """Convert a linear amplitude to dBFS, floored for digital silence."""
    return 20.0 * math.log10(max(value, _DBFS_FLOOR))


def _to_mono(samples: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return a float64 mono view, averaging channels when needed."""
    array = np.asarray(samples, dtype=np.float64)
    if array.ndim == 2:
        return np.mean(array, axis=1)
    return array


def _add(checks: list[CheckResult], name: str, status: Status, detail: str) -> None:
    """Append one check result to the list."""
    checks.append(CheckResult(name, status, detail))


def _format_check(
    checks: list[CheckResult],
    limits: QCThresholds,
    sample_rate: int,
    bit_depth: int,
    channels: int,
) -> None:
    """Check the actual format against the session spec."""
    actual = f"{sample_rate} Hz / {bit_depth}-bit / {channels} ch"
    expected = f"{limits.sample_rate} Hz / {limits.bit_depth}-bit / {limits.channels} ch"
    if actual == expected:
        _add(checks, "format", "pass", actual)
    else:
        _add(checks, "format", "fail", f"got {actual}, expected {expected}")


def _peak_check(checks: list[CheckResult], limits: QCThresholds, peak_dbfs: float) -> None:
    """Check the peak level against the recommended window."""
    if peak_dbfs >= limits.too_loud_peak_dbfs:
        _add(checks, "peak", "fail", f"peak {peak_dbfs:.1f} dBFS is too hot")
    elif peak_dbfs > limits.peak_max_dbfs:
        _add(checks, "peak", "warn", f"peak {peak_dbfs:.1f} dBFS above target window")
    elif peak_dbfs < limits.peak_min_dbfs:
        _add(checks, "peak", "warn", f"peak {peak_dbfs:.1f} dBFS below target window")
    else:
        _add(checks, "peak", "pass", f"peak {peak_dbfs:.1f} dBFS in target window")


def _silence_checks(
    checks: list[CheckResult],
    limits: QCThresholds,
    leading_silence_s: float,
    trailing_silence_s: float,
) -> None:
    """Check leading and trailing silence lengths."""
    if leading_silence_s > limits.max_leading_silence_s:
        _add(checks, "leading_silence", "warn", f"{leading_silence_s:.2f} s leading silence")
    else:
        _add(checks, "leading_silence", "pass", f"{leading_silence_s:.2f} s leading silence")
    if trailing_silence_s > limits.max_trailing_silence_s:
        _add(checks, "trailing_silence", "warn", f"{trailing_silence_s:.2f} s trailing silence")
    else:
        _add(checks, "trailing_silence", "pass", f"{trailing_silence_s:.2f} s trailing silence")


def analyze(
    samples: NDArray[np.float64],
    sample_rate: int,
    bit_depth: int,
    channels: int,
    thresholds: QCThresholds | None = None,
) -> QCReport:
    """Run all quality checks on a take.

    Args:
        samples: Take samples in [-1, 1], shape ``(n,)`` or ``(n, channels)``.
        sample_rate: Actual sample rate in Hz.
        bit_depth: Actual bit depth of the captured PCM.
        channels: Actual channel count.
        thresholds: Thresholds and format spec; defaults to ``QCThresholds()``.

    Returns:
        The aggregated quality report.
    """
    limits = thresholds if thresholds is not None else QCThresholds()
    mono = _to_mono(samples)
    total = int(mono.size)
    checks: list[CheckResult] = []
    _format_check(checks, limits, sample_rate, bit_depth, channels)

    peak = float(np.max(np.abs(mono))) if total else 0.0
    rms = float(np.sqrt(np.mean(np.square(mono)))) if total else 0.0
    dc_offset = float(abs(np.mean(mono))) if total else 0.0
    peak_dbfs = _dbfs(peak)
    rms_dbfs = _dbfs(rms)

    clip_linear = 10.0 ** (limits.clip_dbfs / 20.0)
    clipping_count = int(np.count_nonzero(np.abs(mono) >= clip_linear))
    clipping_ratio = clipping_count / total if total else 0.0
    if clipping_count == 0:
        _add(checks, "clipping", "pass", "no clipped samples")
    else:
        _add(checks, "clipping", "fail", f"{clipping_count} clipped ({clipping_ratio:.4%})")

    _peak_check(checks, limits, peak_dbfs)

    if rms_dbfs < limits.too_quiet_rms_dbfs:
        _add(checks, "level", "fail", f"RMS {rms_dbfs:.1f} dBFS is too quiet")
    else:
        _add(checks, "level", "pass", f"RMS {rms_dbfs:.1f} dBFS")

    frame_len = max(1, round(_FRAME_SECONDS * sample_rate))
    frame_count = total // frame_len
    if frame_count:
        frames = mono[: frame_count * frame_len].reshape(frame_count, frame_len)
        frame_rms = np.sqrt(np.mean(np.square(frames), axis=1))
    else:
        frame_rms = np.array([rms])
    noise_linear = float(np.percentile(frame_rms, _NOISE_PERCENTILE))
    noise_floor_dbfs = _dbfs(noise_linear)
    snr_db = rms_dbfs - noise_floor_dbfs
    if snr_db < limits.min_snr_db:
        _add(checks, "snr", "warn", f"SNR {snr_db:.1f} dB below {limits.min_snr_db:.0f} dB")
    else:
        _add(checks, "snr", "pass", f"SNR {snr_db:.1f} dB")

    if dc_offset > limits.max_dc_offset:
        _add(checks, "dc_offset", "warn", f"DC offset {dc_offset:.4f}")
    else:
        _add(checks, "dc_offset", "pass", f"DC offset {dc_offset:.4f}")

    silence_linear = 10.0 ** (limits.silence_dbfs / 20.0)
    frame_seconds = frame_len / sample_rate
    active = np.nonzero(frame_rms > silence_linear)[0]
    if active.size:
        leading_silence_s = float(active[0]) * frame_seconds
        # A take shorter than one frame is analyzed as a single pseudo-frame.
        trailing_silence_s = float(max(frame_count, 1) - 1 - int(active[-1])) * frame_seconds
    else:
        leading_silence_s = total / sample_rate if sample_rate else 0.0
        trailing_silence_s = 0.0
    _silence_checks(checks, limits, leading_silence_s, trailing_silence_s)

    return QCReport(
        checks=checks,
        peak_dbfs=peak_dbfs,
        rms_dbfs=rms_dbfs,
        noise_floor_dbfs=noise_floor_dbfs,
        snr_db=snr_db,
        clipping_count=clipping_count,
        clipping_ratio=clipping_ratio,
        leading_silence_s=leading_silence_s,
        trailing_silence_s=trailing_silence_s,
        dc_offset=dc_offset,
    )
