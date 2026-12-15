"""Voice activity detection and segmentation of long recordings.

The default detector is numpy-only: per-frame RMS energy with hysteresis
(a higher onset threshold than offset threshold) combined with a
spectral-flatness veto. Speech (voiced or noisy bursts) concentrates
energy in part of the spectrum, giving low flatness; broadband noise
has flatness near 0.5-0.7 and is rejected even when loud. Thresholds
are absolute dBFS values, documented on ``VadConfig``.

``SileroVad`` is an optional adapter for the Silero VAD v5 ONNX model
(MIT license, https://github.com/snakers4/silero-vad). It needs the
``vad`` extra (onnxruntime, MIT) and a model file supplied by the
caller; nothing is downloaded or bundled. The core package and its
tests run without it.
"""

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from multivoice_audio import resample
from multivoice_data.errors import DataError, OptionalDependencyError

_SILENCE_EPSILON = 1e-12
_POWER_EPSILON = 1e-20


@dataclass(frozen=True)
class Interval:
    """A half-open time interval in seconds.

    Attributes:
        start_s: Start time in seconds.
        end_s: End time in seconds.
    """

    start_s: float
    end_s: float

    @property
    def duration_s(self) -> float:
        """Return the interval length in seconds."""
        return self.end_s - self.start_s


@dataclass(frozen=True)
class VadConfig:
    """Parameters of the energy + spectral-flatness detector.

    Defaults are design values for clean speech recordings; tune them
    per corpus and record the values in the datasheet.

    Attributes:
        frame_ms: Analysis frame length in milliseconds (default 20).
        hop_ms: Frame hop in milliseconds (default 10).
        onset_db: RMS level in dBFS at or above which speech may start
            (default -40).
        offset_db: RMS level in dBFS below which speech may end
            (default -50); the gap to onset_db is the hysteresis.
        flatness_max: Maximum spectral flatness (geometric over
            arithmetic mean of the windowed power spectrum, DC removed)
            for speech onset (default 0.4). Band-limited speech measures
            well below 0.1; white noise measures above 0.45.
        min_speech_ms: Detected intervals shorter than this are dropped
            (default 250).
        min_silence_ms: Silence must last this long before an interval
            closes (default 200).
        padding_ms: Padding added to both sides of each interval,
            clamped to the recording (default 50).
    """

    frame_ms: float = 20.0
    hop_ms: float = 10.0
    onset_db: float = -40.0
    offset_db: float = -50.0
    flatness_max: float = 0.4
    min_speech_ms: float = 250.0
    min_silence_ms: float = 200.0
    padding_ms: float = 50.0

    def __post_init__(self) -> None:
        """Validate parameter relationships."""
        if self.frame_ms <= 0 or self.hop_ms <= 0 or self.hop_ms > self.frame_ms:
            raise DataError("vad: require 0 < hop_ms <= frame_ms")
        if self.onset_db <= self.offset_db:
            raise DataError("vad: onset_db must be above offset_db (hysteresis)")
        if not 0 < self.flatness_max <= 1:
            raise DataError("vad: flatness_max must be in (0, 1]")
        if self.min_speech_ms < 0 or self.min_silence_ms <= 0 or self.padding_ms < 0:
            raise DataError("vad: min_speech_ms >= 0, min_silence_ms > 0, padding_ms >= 0")


class VoiceActivityDetector(Protocol):
    """Structural interface for voice activity detectors."""

    def speech_intervals(self, audio: NDArray[np.float64], sample_rate: int) -> list[Interval]:
        """Return padded speech intervals for a mono recording.

        Args:
            audio: Mono float samples.
            sample_rate: Sample rate in Hz.

        Returns:
            Non-overlapping intervals ordered by start time.
        """
        ...


def _intervals_from_flags(
    enter: NDArray[np.bool_],
    stay: NDArray[np.bool_],
    hop_s: float,
    frame_s: float,
    total_s: float,
    min_speech_s: float,
    min_silence_frames: int,
    padding_s: float,
) -> list[Interval]:
    """Run the hysteresis state machine over per-frame onset/sustain flags.

    The end of an interval is the real extent of the last sustained speech
    frame (its hop offset plus the full analysis window), not the frame
    count times the hop; trailing silence that never reached the minimum
    silence run is not counted as speech. Minimum duration is applied to
    that real extent, before padding.
    """
    raw: list[tuple[float, float]] = []
    active = False
    start = 0
    last = 0
    silence_run = 0
    for i in range(enter.size):
        if not active and enter[i]:
            active = True
            start = i
            last = i
            silence_run = 0
        elif active and stay[i]:
            last = i
            silence_run = 0
        elif active:
            silence_run += 1
            if silence_run >= min_silence_frames:
                raw.append((start * hop_s, min(total_s, last * hop_s + frame_s)))
                active = False
    if active:
        raw.append((start * hop_s, min(total_s, last * hop_s + frame_s)))
    padded: list[Interval] = []
    for start_s, end_s in raw:
        if end_s - start_s < min_speech_s:
            continue
        interval = Interval(max(0.0, start_s - padding_s), min(total_s, end_s + padding_s))
        if padded and interval.start_s <= padded[-1].end_s:
            padded[-1] = Interval(padded[-1].start_s, max(padded[-1].end_s, interval.end_s))
        else:
            padded.append(interval)
    return padded


class EnergyVad:
    """Numpy energy + spectral-flatness detector with hysteresis."""

    def __init__(self, config: VadConfig | None = None) -> None:
        """Store the detector configuration (defaults when omitted)."""
        self.config = config if config is not None else VadConfig()

    def speech_intervals(self, audio: NDArray[np.float64], sample_rate: int) -> list[Interval]:
        """Detect speech intervals in a mono recording.

        Args:
            audio: Mono float samples.
            sample_rate: Sample rate in Hz.

        Returns:
            Padded, non-overlapping speech intervals; empty for silence
            or audio shorter than one analysis frame.

        Raises:
            DataError: If the audio is not mono 1-D or the rate is invalid.
        """
        if audio.ndim != 1:
            raise DataError("vad expects mono 1-D audio")
        if sample_rate <= 0:
            raise DataError("sample rate must be positive")
        cfg = self.config
        frame = round(cfg.frame_ms * sample_rate / 1000.0)
        hop = round(cfg.hop_ms * sample_rate / 1000.0)
        if frame < 2 or hop < 1 or audio.size < frame:
            return []
        frames = np.lib.stride_tricks.sliding_window_view(audio, frame)[::hop]
        rms = np.sqrt(np.mean(np.square(frames), axis=1))
        db = 20.0 * np.log10(rms + _SILENCE_EPSILON)
        n_fft = 1 << (frame - 1).bit_length()
        windowed = frames * np.hanning(frame)
        spectrum = np.abs(np.fft.rfft(windowed, n=n_fft, axis=1)) ** 2
        power = spectrum[:, 1:] + _POWER_EPSILON
        flatness = np.exp(np.mean(np.log(power), axis=1)) / np.mean(power, axis=1)
        enter = (db >= cfg.onset_db) & (flatness <= cfg.flatness_max)
        stay = db >= cfg.offset_db
        return _intervals_from_flags(
            enter,
            stay,
            hop_s=hop / sample_rate,
            frame_s=frame / sample_rate,
            total_s=audio.size / sample_rate,
            min_speech_s=cfg.min_speech_ms / 1000.0,
            min_silence_frames=max(1, round(cfg.min_silence_ms / cfg.hop_ms)),
            padding_s=cfg.padding_ms / 1000.0,
        )


class SileroVad:
    """Adapter for the Silero VAD v5 ONNX model (MIT; caller-supplied file).

    Requires the ``vad`` extra (onnxruntime). The interface follows the
    upstream ONNX wrapper: 512-sample chunks at 16 kHz with 64 samples
    of left context, inputs ``input``/``state``/``sr``, and the returned
    state fed into the next chunk. Per-chunk probabilities go through
    the same hysteresis and minimum-duration post-processing as
    ``EnergyVad``, with ``threshold`` for onset and ``threshold - 0.15``
    (the upstream default) for offset.
    """

    def __init__(
        self,
        model_path: Path,
        threshold: float = 0.5,
        config: VadConfig | None = None,
    ) -> None:
        """Load the ONNX session on CPU.

        Args:
            model_path: Path to the Silero VAD v5 ``.onnx`` file.
            threshold: Speech-probability onset threshold (default 0.5).
            config: Post-processing parameters (minimum durations, padding).

        Raises:
            OptionalDependencyError: If onnxruntime is not installed.
            DataError: If the threshold is outside (0, 1].
        """
        if not 0 < threshold <= 1:
            raise DataError("silero threshold must be in (0, 1]")
        try:
            import onnxruntime
        except ImportError as exc:
            raise OptionalDependencyError(
                "SileroVad requires the 'vad' extra (onnxruntime); "
                "install it with: uv sync --package multivoice-data --extra vad"
            ) from exc
        options = onnxruntime.SessionOptions()
        options.inter_op_num_threads = 1
        options.intra_op_num_threads = 1
        self._session = onnxruntime.InferenceSession(
            str(model_path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self._threshold = threshold
        self._neg_threshold = max(threshold - 0.15, 0.01)
        self.config = config if config is not None else VadConfig()

    def speech_intervals(self, audio: NDArray[np.float64], sample_rate: int) -> list[Interval]:
        """Detect speech intervals using per-chunk model probabilities.

        Args:
            audio: Mono float samples.
            sample_rate: Sample rate in Hz; resampled to 16 kHz internally.

        Returns:
            Padded, non-overlapping speech intervals.

        Raises:
            DataError: If the audio is not mono 1-D or the rate is invalid.
        """
        if audio.ndim != 1:
            raise DataError("vad expects mono 1-D audio")
        if sample_rate <= 0:
            raise DataError("sample rate must be positive")
        if audio.size == 0:
            return []
        audio16 = resample(audio, sample_rate, 16000) if sample_rate != 16000 else audio
        chunk = 512
        state = np.zeros((2, 1, 128), dtype=np.float32)
        context = np.zeros((1, 64), dtype=np.float32)
        probs: list[float] = []
        for start in range(0, audio16.size, chunk):
            piece = audio16[start : start + chunk]
            if piece.size < chunk:
                piece = np.pad(piece, (0, chunk - piece.size))
            model_input = np.concatenate([context, piece[None, :].astype(np.float32)], axis=1)
            outputs = self._session.run(
                None,
                {"input": model_input, "state": state, "sr": np.array(16000, dtype=np.int64)},
            )
            out, new_state = outputs
            probs.append(float(out[0][0]))
            state = np.asarray(new_state, dtype=np.float32)
            context = model_input[:, -64:]
        enter = np.array([p >= self._threshold for p in probs], dtype=np.bool_)
        stay = np.array([p >= self._neg_threshold for p in probs], dtype=np.bool_)
        cfg = self.config
        return _intervals_from_flags(
            enter,
            stay,
            hop_s=chunk / 16000.0,
            frame_s=chunk / 16000.0,
            total_s=audio.size / sample_rate,
            min_speech_s=cfg.min_speech_ms / 1000.0,
            min_silence_frames=max(1, round(cfg.min_silence_ms / 32.0)),
            padding_s=cfg.padding_ms / 1000.0,
        )


@dataclass(frozen=True)
class Segment:
    """One segmented utterance cut from a longer recording.

    Attributes:
        start_s: Start time in the source recording, in seconds.
        end_s: End time in the source recording, in seconds.
        audio: The sliced mono samples (a copy).
    """

    start_s: float
    end_s: float
    audio: NDArray[np.float64]


def segment(
    audio: NDArray[np.float64],
    sample_rate: int,
    vad: VoiceActivityDetector | None = None,
    config: VadConfig | None = None,
    min_duration_s: float = 1.0,
    max_duration_s: float = 15.0,
    noise_context_s: float = 0.3,
) -> list[Segment]:
    """Split a long recording into utterances at silences.

    Adjacent speech intervals (including the silence between them) are
    merged greedily while the merged span fits ``max_duration_s``. A
    single span longer than the maximum is hard-split into equal chunks
    of at most the maximum; chunks below ``min_duration_s`` are dropped,
    as are merged spans below the minimum.

    Each surviving span is then extended into the surrounding silence by
    up to ``noise_context_s`` on each side, so a segment keeps enough
    noise context for the frame-percentile SNR estimate to read the noise
    floor instead of speech. Extension is clamped to the recording, to
    the midpoint of the gap to a neighbouring span (so segments never
    overlap), and to ``max_duration_s``.

    Args:
        audio: Mono float samples of the recording.
        sample_rate: Sample rate in Hz.
        vad: Detector to use; defaults to ``EnergyVad(config)``.
        config: Detector configuration when ``vad`` is omitted.
        min_duration_s: Minimum utterance length (default 1 s).
        max_duration_s: Maximum utterance length (default 15 s).
        noise_context_s: Silence kept around each span for SNR estimation
            (default 0.3 s); 0 disables the extension.

    Returns:
        Segments in recording order.

    Raises:
        DataError: If the duration bounds are invalid.
    """
    if min_duration_s <= 0 or max_duration_s < min_duration_s:
        raise DataError("segment: require 0 < min_duration_s <= max_duration_s")
    if noise_context_s < 0:
        raise DataError("segment: noise_context_s must be >= 0")
    detector = vad if vad is not None else EnergyVad(config)
    intervals = detector.speech_intervals(audio, sample_rate)
    merged: list[Interval] = []
    for interval in intervals:
        if merged and interval.end_s - merged[-1].start_s <= max_duration_s:
            merged[-1] = Interval(merged[-1].start_s, interval.end_s)
        else:
            merged.append(interval)
    spans: list[Interval] = []
    for interval in merged:
        if interval.duration_s <= max_duration_s:
            spans.append(interval)
        else:
            chunks = math.ceil(interval.duration_s / max_duration_s)
            step = interval.duration_s / chunks
            for i in range(chunks):
                spans.append(
                    Interval(interval.start_s + i * step, interval.start_s + (i + 1) * step)
                )
    spans = [span for span in spans if span.duration_s >= min_duration_s]
    total_s = audio.size / sample_rate
    segments: list[Segment] = []
    for i, span in enumerate(spans):
        lo = 0.0 if i == 0 else (spans[i - 1].end_s + span.start_s) / 2.0
        hi = total_s if i == len(spans) - 1 else (span.end_s + spans[i + 1].start_s) / 2.0
        left = min(noise_context_s, span.start_s - lo)
        right = min(noise_context_s, hi - span.end_s)
        budget = max_duration_s - span.duration_s
        if left + right > budget:
            scale = budget / (left + right)
            left *= scale
            right *= scale
        start_s = span.start_s - left
        end_s = span.end_s + right
        a = round(start_s * sample_rate)
        b = round(end_s * sample_rate)
        segments.append(Segment(start_s, end_s, audio[a:b].copy()))
    return segments
