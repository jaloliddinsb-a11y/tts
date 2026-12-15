"""Shared builders for recorder tests."""

from collections.abc import Callable, Iterator

import numpy as np
from numpy.typing import NDArray

from multivoice_recorder.cli import CaptureResult, Prompt
from multivoice_recorder.session import SessionManifest, prompt_fingerprint

SR = 48000
PROMPTS = [
    Prompt("tg-general-0001", "Ман имрӯз ба бозор меравам.", "general"),
    Prompt("tg-general-0002", "Мо ҳар рӯз кор мекунем.", "general"),
]
STREAM: dict[str, object] = {
    "device_name": "Fake Mic",
    "sample_rate": 48000.0,
    "channels": 1,
    "sample_format": "float32",
    "hardware_bit_depth": None,
}


def make_manifest(prompts: list[Prompt] | None = None, **overrides: str) -> SessionManifest:
    """Build a manifest whose fingerprint matches the prompts."""
    chosen = PROMPTS if prompts is None else prompts
    values: dict[str, str] = {
        "speaker_id": "spk",
        "session_id": "s01",
        "mic": "m",
        "interface": "i",
        "room": "r",
        "date": "2026-12-15",
        "prompt_set_version": "draft",
        "prompt_fingerprint": prompt_fingerprint((p.id, p.text) for p in chosen),
    }
    values.update(overrides)
    return SessionManifest(**values)


def clean_samples() -> NDArray[np.float64]:
    """One second of tone with 0.2 s of digital silence on each side."""
    t = np.arange(SR) / SR
    speech = 0.3 * np.sin(2.0 * np.pi * 220.0 * t)
    return np.concatenate([np.zeros(int(0.2 * SR)), speech, np.zeros(int(0.2 * SR))])


class FakeCapture:
    """Scriptable capture device returning queued results."""

    def __init__(self, *results: CaptureResult) -> None:
        self.results = list(results) or [CaptureResult(clean_samples(), (), dict(STREAM))]
        self.starts = 0
        self.stops = 0
        self.aborts = 0
        self.played = 0
        self.start_errors: list[Exception] = []

    def start(self, sample_rate: int, channels: int) -> None:
        self.starts += 1
        if self.start_errors:
            raise self.start_errors.pop(0)

    def stop(self) -> CaptureResult:
        self.stops += 1
        return self.results.pop(0) if len(self.results) > 1 else self.results[0]

    def abort(self) -> None:
        self.aborts += 1

    def play(self, samples: NDArray[np.float64], sample_rate: int) -> None:
        self.played += 1


def scripted(keys: list[str]) -> Callable[[str], str]:
    """Return an input function that yields the given keys in order."""
    iterator: Iterator[str] = iter(keys)

    def input_fn(prompt: str) -> str:
        return next(iterator)

    return input_fn
