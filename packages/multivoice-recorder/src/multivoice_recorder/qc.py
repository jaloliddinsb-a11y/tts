"""Audio quality checks for recorded takes (pure numpy).

Every check returns pass / warn / fail with a short English detail and a
Russian detail. The defaults in :class:`QCThresholds` are recommendations
for professional speech recording, not physical limits: peaks are staged
at -12...-6 dBFS to leave headroom, clipping at or above -0.1 dBFS is
rejected, and at least a short stretch of room tone is required before
and after the utterance so a cut-off take cannot pass.

The noise floor is estimated from evidence, not assumed. First choice is
the silent frames at the start and end of the take (digital silence or
room tone below ``silence_dbfs``). If those are too short, the quietest
frames of the take are used, but only when they are clearly quieter than
the take as a whole (``min_noise_separation_db``); otherwise the report
says ``noise_source == "insufficient"`` and leaves the floor and SNR
unset instead of inventing a number. The last, partial analysis frame is
included with its real duration.

Levels are in dBFS; a -200 dBFS floor stands in for digital silence so
reports stay finite. Non-finite, empty, or malformed input raises
:class:`~multivoice_recorder.errors.InvalidAudioError` before any
analysis, so a NaN can never turn into a passing report.
"""

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from multivoice_recorder.errors import InvalidAudioError

Status = Literal["pass", "warn", "fail"]
NoiseSource = Literal["edges", "quiet_frames", "insufficient"]

_DBFS_FLOOR = 1e-10
_FRAME_SECONDS = 0.02
_EPS_S = 1e-6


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
        min_leading_silence_s: Leading silence shorter than this fails,
            because the onset may be cut off (default 0.05 s).
        min_trailing_silence_s: Trailing silence shorter than this fails,
            because the ending may be cut off (default 0.10 s).
        min_noise_evidence_s: Total duration of quiet frames required to
            trust a noise-floor estimate (default 0.10 s).
        min_noise_separation_db: When the noise floor is taken from the
            quietest frames inside the take, they must be at least this
            far below the overall RMS (default 6 dB), otherwise the
            estimate is reported as insufficient.
        sample_rate: Required sample rate in Hz (default 48000).
        bit_depth: Required WAV bit depth (default 24).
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
    min_leading_silence_s: float = 0.05
    min_trailing_silence_s: float = 0.10
    min_noise_evidence_s: float = 0.10
    min_noise_separation_db: float = 6.0
    sample_rate: int = 48000
    bit_depth: int = 24
    channels: int = 1


@dataclass(frozen=True)
class CheckResult:
    """Outcome of one quality check.

    Attributes:
        name: Stable check identifier.
        status: pass, warn, or fail.
        detail: English explanation with the measured value.
        detail_ru: Russian explanation with the measured value.
    """

    name: str
    status: Status
    detail: str
    detail_ru: str = ""


@dataclass(frozen=True)
class QCReport:
    """Aggregated quality report for one take.

    Attributes:
        checks: Individual check results in evaluation order.
        peak_dbfs: Peak sample level in dBFS (all channels).
        rms_dbfs: Overall RMS level in dBFS (channel mix).
        noise_floor_dbfs: Estimated noise floor in dBFS, or None when
            there is not enough evidence.
        snr_db: Estimated signal-to-noise ratio (RMS minus noise floor),
            or None when the noise floor is unknown.
        noise_source: Where the noise floor came from: ``edges`` (silent
            start/end), ``quiet_frames`` (quietest frames in the take),
            or ``insufficient``.
        clipping_count: Number of samples at or above the clip level.
        clipping_ratio: Clipped samples as a fraction of all samples.
        leading_silence_s: Silence before the first active frame, seconds.
        trailing_silence_s: Silence after the last active frame, seconds.
        dc_offset: Absolute mean sample (DC component).
    """

    checks: list[CheckResult]
    peak_dbfs: float
    rms_dbfs: float
    noise_floor_dbfs: float | None
    snr_db: float | None
    noise_source: NoiseSource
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
            "noise_source": self.noise_source,
            "clipping_count": self.clipping_count,
            "clipping_ratio": self.clipping_ratio,
            "leading_silence_s": self.leading_silence_s,
            "trailing_silence_s": self.trailing_silence_s,
            "dc_offset": self.dc_offset,
            "checks": [
                {
                    "name": check.name,
                    "status": check.status,
                    "detail": check.detail,
                    "detail_ru": check.detail_ru,
                }
                for check in self.checks
            ],
        }


def _dbfs(value: float) -> float:
    """Convert a linear amplitude to dBFS, floored for digital silence."""
    return 20.0 * math.log10(max(value, _DBFS_FLOOR))


def _validate(samples: NDArray[np.float64], sample_rate: int, channels: int) -> NDArray[np.float64]:
    """Return samples as a float64 array after validating shape and values.

    Raises:
        InvalidAudioError: For empty, non-float, non-finite, or
            mis-shaped input or an unusable rate or channel count.
    """
    array = np.asarray(samples)
    if array.dtype.kind != "f":
        raise InvalidAudioError(
            f"samples must be floating point in [-1, 1], got dtype {array.dtype}"
        )
    if sample_rate < 1 or channels < 1:
        raise InvalidAudioError(f"invalid format: {sample_rate} Hz, {channels} ch")
    if array.ndim not in (1, 2):
        raise InvalidAudioError(f"samples must be 1-D or 2-D, got {array.ndim}-D")
    actual_channels = 1 if array.ndim == 1 else array.shape[1]
    if actual_channels != channels:
        raise InvalidAudioError(
            f"sample array has {actual_channels} channel(s) but {channels} declared"
        )
    if array.size == 0:
        raise InvalidAudioError("no samples: the take is empty")
    if not np.all(np.isfinite(array)):
        raise InvalidAudioError("samples contain NaN or infinity")
    return array.astype(np.float64, copy=False)


def _add(checks: list[CheckResult], name: str, status: Status, en: str, ru: str) -> None:
    """Append one bilingual check result to the list."""
    checks.append(CheckResult(name, status, en, ru))


def _format_check(
    checks: list[CheckResult],
    limits: QCThresholds,
    sample_rate: int,
    bit_depth: int | None,
    channels: int,
) -> None:
    """Check negotiated rate/channels and the WAV bit depth against the spec."""
    expected = f"{limits.sample_rate} Hz / {limits.bit_depth}-bit / {limits.channels} ch"
    depth = f"{bit_depth}-bit" if bit_depth is not None else "bit depth not verified"
    depth_ru = f"{bit_depth} бит" if bit_depth is not None else "разрядность не проверена"
    actual = f"{sample_rate} Hz / {depth} / {channels} ch"
    actual_ru = f"{sample_rate} Гц / {depth_ru} / {channels} кан."
    ok = (
        sample_rate == limits.sample_rate
        and channels == limits.channels
        and (bit_depth is None or bit_depth == limits.bit_depth)
    )
    if ok:
        _add(checks, "format", "pass", actual, actual_ru)
    else:
        _add(
            checks,
            "format",
            "fail",
            f"got {actual}, expected {expected}",
            f"получено {actual_ru}, требуется {limits.sample_rate} Гц / "
            f"{limits.bit_depth} бит / {limits.channels} кан.",
        )


def _peak_check(checks: list[CheckResult], limits: QCThresholds, peak_dbfs: float) -> None:
    """Check the peak level against the recommended window."""
    p = f"{peak_dbfs:.1f}"
    if peak_dbfs >= limits.too_loud_peak_dbfs:
        _add(
            checks,
            "peak",
            "fail",
            f"peak {p} dBFS is too hot; lower the input gain",
            f"пик {p} dBFS слишком высокий; уменьшите усиление",
        )
    elif peak_dbfs > limits.peak_max_dbfs:
        _add(
            checks,
            "peak",
            "warn",
            f"peak {p} dBFS above the target window",
            f"пик {p} dBFS выше целевого диапазона",
        )
    elif peak_dbfs < limits.peak_min_dbfs:
        _add(
            checks,
            "peak",
            "warn",
            f"peak {p} dBFS below the target window",
            f"пик {p} dBFS ниже целевого диапазона",
        )
    else:
        _add(
            checks,
            "peak",
            "pass",
            f"peak {p} dBFS in the target window",
            f"пик {p} dBFS в целевом диапазоне",
        )


def _frame_rms(
    mono: NDArray[np.float64], frame_len: int
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Return per-frame RMS and frame lengths; the last frame may be partial."""
    total = mono.size
    starts = np.arange(0, total, frame_len)
    sums = np.add.reduceat(np.square(mono), starts)
    lengths = np.diff(np.append(starts, total)).astype(np.int64)
    return np.sqrt(sums / lengths), lengths


def _power_mean_rms(rms: NDArray[np.float64], lengths: NDArray[np.int64]) -> float:
    """Return the RMS of several frames, weighting each by its length."""
    return float(np.sqrt(np.sum(np.square(rms) * lengths) / np.sum(lengths)))


def _estimate_noise(
    frame_rms: NDArray[np.float64],
    lengths: NDArray[np.int64],
    active: NDArray[np.bool_],
    sample_rate: int,
    overall_rms: float,
    limits: QCThresholds,
) -> tuple[float | None, NoiseSource]:
    """Estimate the noise-floor RMS (linear) and where the evidence came from."""
    needed = limits.min_noise_evidence_s - _EPS_S
    edge = np.zeros(frame_rms.size, dtype=np.bool_)
    if active.any():
        first = int(np.argmax(active))
        last = int(active.size - 1 - np.argmax(active[::-1]))
        edge[:first] = True
        edge[last + 1 :] = True
    else:
        edge[:] = True
    if float(lengths[edge].sum()) / sample_rate >= needed:
        return _power_mean_rms(frame_rms[edge], lengths[edge]), "edges"
    # Too little silence at the edges: fall back to the quietest frames.
    order = np.argsort(frame_rms, kind="stable")
    cumulative = np.cumsum(lengths[order]) / sample_rate
    if cumulative[-1] < needed:
        return None, "insufficient"
    count = int(np.searchsorted(cumulative, needed)) + 1
    chosen = order[:count]
    noise = _power_mean_rms(frame_rms[chosen], lengths[chosen])
    if noise > 0.0 and _dbfs(overall_rms) - _dbfs(noise) < limits.min_noise_separation_db:
        return None, "insufficient"
    return noise, "quiet_frames"


def _snr_check(
    checks: list[CheckResult], limits: QCThresholds, snr_db: float | None, source: NoiseSource
) -> None:
    """Report SNR, or that there was not enough silence to estimate it."""
    if snr_db is None:
        _add(
            checks,
            "snr",
            "warn",
            "not enough silence to estimate noise; keep 0.2 s of room tone before and "
            "after the sentence",
            "недостаточно тишины для оценки шума; оставляйте 0,2 с тишины до и после фразы",
        )
    elif snr_db < limits.min_snr_db:
        _add(
            checks,
            "snr",
            "warn",
            f"SNR {snr_db:.1f} dB below {limits.min_snr_db:.0f} dB ({source})",
            f"SNR {snr_db:.1f} дБ ниже {limits.min_snr_db:.0f} дБ: слишком шумно",
        )
    else:
        _add(checks, "snr", "pass", f"SNR {snr_db:.1f} dB ({source})", f"SNR {snr_db:.1f} дБ")


def _margin_check(
    checks: list[CheckResult],
    name: str,
    seconds: float,
    minimum: float,
    maximum: float,
    labels: tuple[str, str],
) -> None:
    """Check one silence margin against its minimum (fail) and maximum (warn)."""
    en, ru = labels
    value = f"{seconds:.2f}"
    if seconds < minimum - _EPS_S:
        _add(
            checks,
            name,
            "fail",
            f"{value} s {en}: shorter than {minimum:.2f} s, the speech may be cut off",
            f"{value} с {ru}: меньше {minimum:.2f} с, речь может быть обрезана",
        )
    elif seconds > maximum:
        _add(
            checks,
            name,
            "warn",
            f"{value} s {en}: longer than {maximum:.1f} s",
            f"{value} с {ru}: дольше {maximum:.1f} с",
        )
    else:
        _add(checks, name, "pass", f"{value} s {en}", f"{value} с {ru}")


def analyze(
    samples: NDArray[np.float64],
    sample_rate: int,
    bit_depth: int | None,
    channels: int,
    thresholds: QCThresholds | None = None,
) -> QCReport:
    """Run all quality checks on a take.

    Args:
        samples: Take samples in [-1, 1], shape ``(n,)`` or ``(n, channels)``.
        sample_rate: Actual (negotiated) sample rate in Hz.
        bit_depth: Bit depth of the written WAV, or None when it is not
            known or not yet verified; None is reported but never fails.
        channels: Actual channel count.
        thresholds: Thresholds and format spec; defaults to ``QCThresholds()``.

    Returns:
        The aggregated quality report.

    Raises:
        InvalidAudioError: If the samples are empty, non-finite, not
            floating point, or inconsistent with the stated format.
    """
    limits = thresholds if thresholds is not None else QCThresholds()
    array = _validate(samples, sample_rate, channels)
    mono = np.mean(array, axis=1) if array.ndim == 2 else array
    total = int(mono.size)
    checks: list[CheckResult] = []
    _format_check(checks, limits, sample_rate, bit_depth, channels)

    magnitude = np.abs(array)
    peak_dbfs = _dbfs(float(np.max(magnitude)))
    rms = float(np.sqrt(np.mean(np.square(mono))))
    rms_dbfs = _dbfs(rms)
    dc_offset = float(abs(np.mean(mono)))

    clip_linear = 10.0 ** (limits.clip_dbfs / 20.0)
    clipping_count = int(np.count_nonzero(magnitude >= clip_linear))
    clipping_ratio = clipping_count / int(array.size)
    if clipping_count == 0:
        _add(checks, "clipping", "pass", "no clipped samples", "клиппинга нет")
    else:
        _add(
            checks,
            "clipping",
            "fail",
            f"{clipping_count} clipped samples ({clipping_ratio:.4%}); lower the gain",
            f"клиппинг: {clipping_count} сэмплов ({clipping_ratio:.4%}); уменьшите усиление",
        )

    _peak_check(checks, limits, peak_dbfs)

    if rms_dbfs < limits.too_quiet_rms_dbfs:
        _add(
            checks,
            "level",
            "fail",
            f"RMS {rms_dbfs:.1f} dBFS is too quiet",
            f"RMS {rms_dbfs:.1f} dBFS слишком тихо",
        )
    else:
        _add(checks, "level", "pass", f"RMS {rms_dbfs:.1f} dBFS", f"RMS {rms_dbfs:.1f} dBFS")

    frame_len = max(1, round(_FRAME_SECONDS * sample_rate))
    frame_rms, lengths = _frame_rms(mono, frame_len)
    active = frame_rms > 10.0 ** (limits.silence_dbfs / 20.0)

    noise_linear, noise_source = _estimate_noise(
        frame_rms, lengths, active, sample_rate, rms, limits
    )
    noise_floor_dbfs = _dbfs(noise_linear) if noise_linear is not None else None
    snr_db = rms_dbfs - noise_floor_dbfs if noise_floor_dbfs is not None else None
    _snr_check(checks, limits, snr_db, noise_source)

    if dc_offset > limits.max_dc_offset:
        _add(
            checks,
            "dc_offset",
            "warn",
            f"DC offset {dc_offset:.4f}",
            f"постоянная составляющая {dc_offset:.4f}",
        )
    else:
        _add(
            checks,
            "dc_offset",
            "pass",
            f"DC offset {dc_offset:.4f}",
            f"постоянная составляющая {dc_offset:.4f}",
        )

    if active.any():
        first = int(np.argmax(active))
        last = int(active.size - 1 - np.argmax(active[::-1]))
        leading_silence_s = float(lengths[:first].sum()) / sample_rate
        trailing_silence_s = float(lengths[last + 1 :].sum()) / sample_rate
        _margin_check(
            checks,
            "leading_silence",
            leading_silence_s,
            limits.min_leading_silence_s,
            limits.max_leading_silence_s,
            ("leading silence", "тишины в начале"),
        )
        _margin_check(
            checks,
            "trailing_silence",
            trailing_silence_s,
            limits.min_trailing_silence_s,
            limits.max_trailing_silence_s,
            ("trailing silence", "тишины в конце"),
        )
    else:
        leading_silence_s = total / sample_rate
        trailing_silence_s = 0.0
        _add(
            checks,
            "speech",
            "fail",
            f"no speech: every frame is below {limits.silence_dbfs:.0f} dBFS",
            f"речи нет: все кадры тише {limits.silence_dbfs:.0f} dBFS",
        )

    return QCReport(
        checks=checks,
        peak_dbfs=peak_dbfs,
        rms_dbfs=rms_dbfs,
        noise_floor_dbfs=noise_floor_dbfs,
        snr_db=snr_db,
        noise_source=noise_source,
        clipping_count=clipping_count,
        clipping_ratio=clipping_ratio,
        leading_silence_s=leading_silence_s,
        trailing_silence_s=trailing_silence_s,
        dc_offset=dc_offset,
    )
