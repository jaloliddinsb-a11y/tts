"""Quality filters and loudness normalization for training utterances.

Every filter returns a stable reason code so rejections can be counted
in the datasheet. The SNR estimate is the ratio of the 90th to the 10th
percentile of 20 ms frame powers (10 ms hop): it assumes at least ~10%
of frames are non-speech, which VAD padding and natural pauses provide;
on audio that is speech end to end it reads low by design. Loudness
uses the multivoice-audio ungated BS.1770 approximation, and
normalization reuses its loudness and true-peak stages.
"""

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from multivoice_audio import approximate_loudness_lufs, normalize_loudness, resample
from multivoice_data.errors import DataError
from multivoice_data.manifest import QualityMetrics
from multivoice_text import available_languages, normalize

_CLIPPING_THRESHOLD = 0.999
_SILENCE_THRESHOLD = 10.0 ** (-50.0 / 20.0)
_FRAME_S = 0.020
_HOP_S = 0.010
_POWER_EPSILON = 1e-12


@dataclass(frozen=True)
class QualityPolicy:
    """Acceptance bounds for utterance quality.

    Defaults are design values for read speech; tune per corpus and
    record the values in the datasheet.

    Attributes:
        min_duration_s: Minimum utterance duration (default 1 s).
        max_duration_s: Maximum utterance duration (default 30 s).
        max_clipping_ratio: Maximum fraction of samples at or beyond
            +/-0.999 full scale (default 0.01).
        min_snr_db: Minimum estimated SNR (default 15 dB).
        min_loudness_lufs: Minimum approximate loudness (default -35 LUFS).
        max_loudness_lufs: Maximum approximate loudness (default -10 LUFS).
        max_silence_ratio: Maximum fraction of samples below -50 dBFS
            (default 0.5).
        min_speech_rate: Minimum normalized characters per second
            (default 2); catches empty or truncated transcripts.
        max_speech_rate: Maximum normalized characters per second
            (default 30); catches text far longer than the audio.
        sample_rate: Required sample rate in Hz, or None to accept any
            positive rate (default None).
    """

    min_duration_s: float = 1.0
    max_duration_s: float = 30.0
    max_clipping_ratio: float = 0.01
    min_snr_db: float = 15.0
    min_loudness_lufs: float = -35.0
    max_loudness_lufs: float = -10.0
    max_silence_ratio: float = 0.5
    min_speech_rate: float = 2.0
    max_speech_rate: float = 30.0
    sample_rate: int | None = None

    def __post_init__(self) -> None:
        """Validate bound relationships."""
        if not 0 < self.min_duration_s < self.max_duration_s:
            raise DataError("quality: require 0 < min_duration_s < max_duration_s")
        if not 0 <= self.max_clipping_ratio <= 1 or not 0 <= self.max_silence_ratio <= 1:
            raise DataError("quality: ratios must be in [0, 1]")
        if self.min_loudness_lufs >= self.max_loudness_lufs:
            raise DataError("quality: min_loudness_lufs must be below max_loudness_lufs")
        if not 0 < self.min_speech_rate < self.max_speech_rate:
            raise DataError("quality: require 0 < min_speech_rate < max_speech_rate")
        if self.sample_rate is not None and self.sample_rate <= 0:
            raise DataError("quality: sample_rate must be positive or None")


@dataclass(frozen=True)
class QualityResult:
    """Outcome of evaluating one utterance against a policy.

    Attributes:
        accepted: True when no filter rejected the utterance.
        reasons: Stable reason codes in fixed order: duration,
            sample_rate, clipping, snr, loudness, silence, speech_rate,
            channels.
        metrics: Measured metrics; None when the audio shape made
            measurement impossible (non-mono or empty).
    """

    accepted: bool
    reasons: tuple[str, ...]
    metrics: QualityMetrics | None


def normalize_text(text: str, language: str) -> str:
    """Normalize text with the frontend when the language is registered.

    Args:
        text: Raw transcript.
        language: BCP 47 language tag.

    Returns:
        Spoken-form text for registered languages; the input unchanged
        for languages without a frontend pack.
    """
    if language in available_languages():
        return normalize(text, language)
    return text


def _frame_powers(audio: NDArray[np.float64], sample_rate: int) -> NDArray[np.float64]:
    """Return mean powers of 20 ms frames at a 10 ms hop."""
    frame = round(_FRAME_S * sample_rate)
    hop = round(_HOP_S * sample_rate)
    if frame < 1 or hop < 1 or audio.size < frame:
        return np.empty(0, dtype=np.float64)
    frames = np.lib.stride_tricks.sliding_window_view(audio, frame)[::hop]
    powers: NDArray[np.float64] = np.mean(np.square(frames), axis=1)
    return powers


def estimate_noise_floor_db(audio: NDArray[np.float64], sample_rate: int) -> float | None:
    """Estimate the noise floor of a recording from frame-power percentiles.

    Args:
        audio: Mono float samples (ideally the whole original recording).
        sample_rate: Sample rate in Hz.

    Returns:
        10*log10 of the lower 10th-percentile frame power, or None when
        fewer than two frames are available.
    """
    powers = _frame_powers(audio, sample_rate)
    if powers.size < 2:
        return None
    # Lower rank: linear interpolation at the ~10% silence boundary lifts p10 into speech.
    p10 = float(np.percentile(powers, 10, method="lower"))
    return 10.0 * math.log10(p10 + _POWER_EPSILON)


def estimate_snr_db(
    audio: NDArray[np.float64], sample_rate: int, noise_floor_db: float | None = None
) -> float:
    """Estimate SNR from frame-power percentiles.

    Args:
        audio: Mono float samples.
        sample_rate: Sample rate in Hz.
        noise_floor_db: Noise floor measured on the original recording
            (see :func:`estimate_noise_floor_db`). When given it replaces
            the clip's own 10th-percentile power, so a segment cut tight
            around speech is not penalized for lacking silence.

    Returns:
        10*log10(p90/noise) of frame powers in dB; 0 when fewer than two
        frames are available.
    """
    powers = _frame_powers(audio, sample_rate)
    if powers.size < 2:
        return 0.0
    if noise_floor_db is None:
        noise = float(np.percentile(powers, 10, method="lower")) + _POWER_EPSILON
    else:
        noise = 10.0 ** (noise_floor_db / 10.0)
    p90 = float(np.percentile(powers, 90))
    return 10.0 * math.log10((p90 + _POWER_EPSILON) / noise)


def evaluate(
    audio: NDArray[np.float64],
    sample_rate: int,
    text: str,
    policy: QualityPolicy | None = None,
    language: str = "tg",
    noise_floor_db: float | None = None,
) -> QualityResult:
    """Evaluate one utterance against the quality policy.

    Args:
        audio: Mono float samples.
        sample_rate: Sample rate in Hz.
        text: Raw transcript (normalized internally for the speech rate).
        policy: Acceptance bounds; defaults when omitted.
        language: BCP 47 tag used for text normalization.
        noise_floor_db: Recording-level noise floor for the SNR estimate.

    Returns:
        The acceptance decision, reason codes, and measured metrics.
    """
    if audio.ndim != 1:
        return QualityResult(accepted=False, reasons=("channels",), metrics=None)
    if audio.size == 0:
        return QualityResult(accepted=False, reasons=("duration",), metrics=None)
    cfg = policy if policy is not None else QualityPolicy()
    duration_s = audio.size / sample_rate
    normalized = normalize_text(text, language)
    characters = sum(1 for c in normalized if not c.isspace())
    loudness = approximate_loudness_lufs(audio)
    metrics = QualityMetrics(
        clipping_ratio=float(np.mean(np.abs(audio) >= _CLIPPING_THRESHOLD)),
        snr_db=estimate_snr_db(audio, sample_rate, noise_floor_db),
        loudness_lufs=None if math.isinf(loudness) else loudness,
        silence_ratio=float(np.mean(np.abs(audio) < _SILENCE_THRESHOLD)),
        speech_rate=characters / duration_s,
    )
    reasons: list[str] = []
    if not cfg.min_duration_s <= duration_s <= cfg.max_duration_s:
        reasons.append("duration")
    if cfg.sample_rate is not None and sample_rate != cfg.sample_rate:
        reasons.append("sample_rate")
    if metrics.clipping_ratio > cfg.max_clipping_ratio:
        reasons.append("clipping")
    if metrics.snr_db < cfg.min_snr_db:
        reasons.append("snr")
    if metrics.loudness_lufs is None or not (
        cfg.min_loudness_lufs <= metrics.loudness_lufs <= cfg.max_loudness_lufs
    ):
        reasons.append("loudness")
    if metrics.silence_ratio > cfg.max_silence_ratio:
        reasons.append("silence")
    if not cfg.min_speech_rate <= metrics.speech_rate <= cfg.max_speech_rate:
        reasons.append("speech_rate")
    return QualityResult(accepted=not reasons, reasons=tuple(reasons), metrics=metrics)


def prepare_audio(
    audio: NDArray[np.float64],
    orig_sr: int,
    target_sr: int = 24000,
    target_lufs: float = -16.0,
    true_peak_dbtp: float = -1.0,
) -> NDArray[np.float64]:
    """Resample and loudness-normalize audio for training.

    Reuses the multivoice-audio resampler, loudness normalization, and
    true-peak limiter; silence passes through unchanged.

    Args:
        audio: Mono float samples.
        orig_sr: Input sample rate in Hz.
        target_sr: Output sample rate in Hz (default 24000).
        target_lufs: Loudness target (default -16 LUFS for speech).
        true_peak_dbtp: True-peak ceiling after gain (default -1 dBTP).

    Returns:
        Prepared mono audio at ``target_sr``.
    """
    resampled = resample(audio, orig_sr, target_sr)
    return normalize_loudness(resampled, target_lufs=target_lufs, true_peak_dbtp=true_peak_dbtp)
