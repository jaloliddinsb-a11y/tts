"""Forced alignment of audio to text tokens.

``Aligner`` is the protocol; ``UniformAligner`` is a dependency-free
baseline (equal spans, no confidence) used in tests and as a fallback.
``CtcForcedAligner`` adapts ``torchaudio.functional.forced_align`` and
accepts any CTC emission model supplied by the caller; it needs the
``align`` extra (torch BSD-3-Clause, torchaudio BSD-2-Clause) and is
imported lazily so the core runs without it.

Licensing (ADR 0014): the MMS-FA (MMS CTC aligner) weights are
CC-BY-NC-4.0. NC artifacts never enter released weights, their training
data, or distillation targets; the MMS aligner is at most an internal
data-preparation tool after explicit legal review, and its use is not
enabled or bundled here. Permissive CTC alignment weights for Tajik
are **to be evaluated**: the two Apache-2.0 Tajik ASRs recorded in
ADR 0011 are candidates for emission models, but their alignment
quality and exact revision terms must be verified before use. This
module ships no weights and invents none.
"""

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from multivoice_data.errors import DataError, OptionalDependencyError


@dataclass(frozen=True)
class Span:
    """One aligned token span.

    Attributes:
        label: The token (word or phoneme) this span covers.
        start_s: Start time in seconds.
        end_s: End time in seconds.
        confidence: Model confidence in [0, 1]; 0 means "no estimate".
    """

    label: str
    start_s: float
    end_s: float
    confidence: float


class Aligner(Protocol):
    """Structural interface for forced aligners."""

    def align(
        self, audio: NDArray[np.float64], sample_rate: int, tokens: Sequence[str]
    ) -> list[Span]:
        """Align audio to an ordered token sequence.

        Args:
            audio: Mono float samples.
            sample_rate: Sample rate in Hz.
            tokens: Words or phonemes in spoken order.

        Returns:
            One span per token, in order, covering the audio.
        """
        ...


class UniformAligner:
    """Baseline aligner: equal-duration spans, confidence 0 (no estimate)."""

    def align(
        self, audio: NDArray[np.float64], sample_rate: int, tokens: Sequence[str]
    ) -> list[Span]:
        """Divide the audio equally among the tokens.

        Args:
            audio: Mono float samples.
            sample_rate: Sample rate in Hz.
            tokens: Words or phonemes in spoken order.

        Returns:
            Equal spans with confidence 0; empty for empty tokens.

        Raises:
            DataError: If the audio is empty or not mono 1-D, or the
                sample rate is invalid.
        """
        if audio.ndim != 1 or audio.size == 0:
            raise DataError("align expects non-empty mono 1-D audio")
        if sample_rate <= 0:
            raise DataError("sample rate must be positive")
        if not tokens:
            return []
        duration_s = audio.size / sample_rate
        step = duration_s / len(tokens)
        return [
            Span(label=token, start_s=i * step, end_s=(i + 1) * step, confidence=0.0)
            for i, token in enumerate(tokens)
        ]


class CtcForcedAligner:
    """Forced alignment via torchaudio CTC emissions (``align`` extra).

    The caller supplies the emission model as a callable returning
    log-probabilities of shape (frames, vocabulary) for the audio, plus
    the token-to-id mapping of that model. Frame times are derived from
    the audio duration and the emission frame count. Span confidence is
    the geometric mean of the per-frame alignment probabilities.
    """

    def __init__(
        self,
        emit: Callable[[NDArray[np.float64], int], NDArray[np.float64]],
        token_to_id: Mapping[str, int],
        blank_id: int = 0,
    ) -> None:
        """Store the emission model and vocabulary mapping.

        Args:
            emit: Callable mapping (audio, sample_rate) to CTC
                log-probabilities of shape (frames, vocabulary).
            token_to_id: Token-to-id mapping of the emission model.
            blank_id: CTC blank id (default 0).
        """
        self._emit = emit
        self._token_to_id = token_to_id
        self._blank_id = blank_id

    def align(
        self, audio: NDArray[np.float64], sample_rate: int, tokens: Sequence[str]
    ) -> list[Span]:
        """Align audio to tokens with CTC forced alignment.

        Args:
            audio: Mono float samples.
            sample_rate: Sample rate in Hz.
            tokens: Words or phonemes present in the vocabulary.

        Returns:
            One span per token, in order.

        Raises:
            OptionalDependencyError: If torch/torchaudio are missing.
            DataError: If the audio is invalid, a token is unknown, or
                the emissions are too short for the token sequence.
        """
        if audio.ndim != 1 or audio.size == 0:
            raise DataError("align expects non-empty mono 1-D audio")
        if sample_rate <= 0:
            raise DataError("sample rate must be positive")
        if not tokens:
            return []
        try:
            import torch
            from torchaudio import functional as ta_functional
        except ImportError as exc:
            raise OptionalDependencyError(
                "CtcForcedAligner requires the 'align' extra (torch, torchaudio); "
                "install it with: uv sync --package multivoice-data --extra align"
            ) from exc
        ids: list[int] = []
        for token in tokens:
            if token not in self._token_to_id:
                raise DataError(f"token {token!r} is not in the aligner vocabulary")
            ids.append(self._token_to_id[token])
        emissions = np.asarray(self._emit(audio, sample_rate), dtype=np.float64)
        if emissions.ndim != 2 or emissions.shape[0] < len(ids):
            raise DataError("emissions must be (frames, vocabulary) with frames >= len(tokens)")
        if max(ids) >= emissions.shape[1] or min(ids) < 0:
            raise DataError("token ids are outside the emission vocabulary")
        log_probs = torch.from_numpy(emissions).unsqueeze(0)
        targets = torch.tensor([ids], dtype=torch.int32)
        labels, scores = ta_functional.forced_align(log_probs, targets, blank=self._blank_id)
        frame_labels = labels[0].tolist()
        frame_scores = scores[0].tolist()
        return self._spans_from_frames(frame_labels, frame_scores, audio.size / sample_rate, tokens)

    def _spans_from_frames(
        self,
        frame_labels: list[int],
        frame_scores: list[float],
        duration_s: float,
        tokens: Sequence[str],
    ) -> list[Span]:
        """Group aligned frames into per-token spans.

        Each contiguous non-blank run is one token; a blank between two
        runs of the same id keeps them as separate repeated tokens. The
        resulting label sequence must equal the target token sequence.
        """
        frame_s = duration_s / len(frame_labels)
        id_to_token = {self._token_to_id[t]: t for t in tokens}
        runs: list[tuple[int, int, int, float, int]] = []
        current: int | None = None
        start = 0
        score_sum = 0.0
        count = 0
        for i, (label, score) in enumerate(zip(frame_labels, frame_scores, strict=True)):
            if label == self._blank_id or label != current:
                if current is not None:
                    runs.append((current, start, i, score_sum, count))
                if label == self._blank_id:
                    current = None
                else:
                    current = label
                    start = i
                    score_sum = score
                    count = 1
            else:
                score_sum += score
                count += 1
        if current is not None:
            runs.append((current, start, len(frame_labels), score_sum, count))
        spans: list[Span] = []
        for label, a, b, total, n in runs:
            token = id_to_token.get(label)
            if token is None:
                raise DataError(f"aligned id {label} is not among the requested tokens")
            spans.append(
                Span(
                    label=token,
                    start_s=a * frame_s,
                    end_s=b * frame_s,
                    confidence=math.exp(total / n),
                )
            )
        if [span.label for span in spans] != list(tokens):
            raise DataError("aligned token sequence does not match the target transcript")
        return spans
