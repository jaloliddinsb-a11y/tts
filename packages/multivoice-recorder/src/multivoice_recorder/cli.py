"""Interactive terminal recorder for MultiVoice pilot voices.

The loop shows each prompt, records on Enter and stops on Enter, runs
immediate QC with Russian and English messages, and offers accept /
re-take / skip / play back / quit. Audio capture goes through the
:class:`AudioCapture` protocol; the real implementation imports
``sounddevice`` lazily so tests and CI run without PortAudio by injecting
a fake device.
"""

import argparse
import sys
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from multivoice_recorder import session
from multivoice_recorder.errors import CaptureError
from multivoice_recorder.qc import QCReport, QCThresholds, Status, analyze
from multivoice_recorder.session import SessionManifest

MESSAGES: dict[str, tuple[str, str]] = {
    "enter_start": ("Нажмите Enter, чтобы начать запись.", "Press Enter to start recording."),
    "enter_stop": (
        "Идёт запись. Нажмите Enter, чтобы остановить.",
        "Recording. Press Enter to stop.",
    ),
    "menu": (
        "[a] принять  [r] переснять  [s] пропустить  [p] прослушать  [q] выход",
        "[a] accept  [r] re-take  [s] skip  [p] play back  [q] quit",
    ),
    "accepted": ("Принято.", "Accepted."),
    "retake": ("Переснимаем.", "Re-taking."),
    "skipped": ("Пропущено.", "Skipped."),
    "bye": ("Сессия завершена.", "Session finished."),
    "unknown": ("Неизвестная клавиша.", "Unknown key."),
    "qc_header": ("Контроль качества:", "Quality control:"),
    "skipped_accepted": ("уже принято, пропуск", "already accepted, skipping"),
}
_STATUS_RU: dict[Status, str] = {"pass": "ОК", "warn": "ВНИМАНИЕ", "fail": "ОШИБКА"}
_STATUS_EN: dict[Status, str] = {"pass": "PASS", "warn": "WARN", "fail": "FAIL"}
_ACTIONS: dict[str, str] = {"a": "accept", "r": "retake", "s": "skip", "q": "quit"}


@dataclass(frozen=True)
class Prompt:
    """One prompt to record.

    Attributes:
        id: Prompt id, e.g. ``tg-general-0001``.
        text: Written Tajik sentence.
        category: Prompt category.
    """

    id: str
    text: str
    category: str


class AudioCapture(Protocol):
    """Minimal audio device interface used by the recording loop."""

    def start(self, sample_rate: int, channels: int) -> None:
        """Begin capturing audio."""
        ...

    def stop(self) -> NDArray[np.float64]:
        """Stop capturing and return the recorded mono samples."""
        ...

    def play(self, samples: NDArray[np.float64], sample_rate: int) -> None:
        """Play samples back to the speaker."""
        ...


class SounddeviceCapture:
    """AudioCapture backed by sounddevice (the ``capture`` extra)."""

    def __init__(self) -> None:
        """Import sounddevice lazily and prepare an empty buffer."""
        try:
            import sounddevice as sd
        except (ImportError, OSError) as exc:
            raise CaptureError(
                "sounddevice/PortAudio unavailable; install multivoice-recorder[capture]"
            ) from exc
        # sounddevice ships no type stubs; its handles are dynamically typed.
        self._sd: Any = sd
        self._stream: Any = None
        self._frames: list[NDArray[np.float64]] = []

    def start(self, sample_rate: int, channels: int) -> None:
        """Open an input stream and collect callback frames."""
        self._frames = []

        def callback(
            indata: NDArray[np.float64], frames: int, time_info: object, status: object
        ) -> None:
            """Buffer one callback frame."""
            self._frames.append(indata.copy())

        self._stream = self._sd.InputStream(
            samplerate=sample_rate, channels=channels, dtype="float64", callback=callback
        )
        self._stream.start()

    def stop(self) -> NDArray[np.float64]:
        """Close the stream and return the captured mono samples."""
        self._stream.stop()
        self._stream.close()
        if not self._frames:
            return np.zeros(0, dtype=np.float64)
        data = np.concatenate(self._frames, axis=0)
        if data.ndim == 2:
            return np.mean(data, axis=1)
        return data

    def play(self, samples: NDArray[np.float64], sample_rate: int) -> None:
        """Play samples and block until playback finishes."""
        self._sd.play(samples, sample_rate)
        self._sd.wait()


def load_prompts(directory: Path) -> list[Prompt]:
    """Read prompts from every TSV in a directory (header skipped).

    Args:
        directory: Directory of per-category prompt TSV files.

    Returns:
        Prompts in file then line order. Use ``scripts/prompt_coverage.py``
        for strict validation before recording.
    """
    prompts: list[Prompt] = []
    for path in sorted(directory.glob("*.tsv")):
        lines = path.read_text(encoding="utf-8").splitlines()
        for line in lines[1:]:
            if not line.strip():
                continue
            fields = line.split("\t")
            if len(fields) < 2:
                continue
            category = fields[2] if len(fields) > 2 else ""
            prompts.append(Prompt(id=fields[0], text=fields[1], category=category))
    return prompts


def _msg(key: str) -> str:
    """Return a bilingual (Russian then English) message."""
    ru, en = MESSAGES[key]
    return f"{ru}\n{en}"


def _show_qc(report: QCReport, out: Callable[[str], None]) -> None:
    """Print the QC summary and each check."""
    out(_msg("qc_header"))
    out(f"QC: {_STATUS_RU[report.status]} / {_STATUS_EN[report.status]}")
    for check in report.checks:
        out(f"  [{check.status}] {check.name}: {check.detail}")


def _record_take(
    prompt: Prompt,
    manifest: SessionManifest,
    directory: Path,
    capture: AudioCapture,
    input_fn: Callable[[str], str],
    out: Callable[[str], None],
    thresholds: QCThresholds | None,
) -> tuple[NDArray[np.float64], QCReport, str]:
    """Record one take, run QC, and write the WAV and sidecar."""
    out(_msg("enter_start"))
    input_fn("")
    started = datetime.now(UTC).isoformat()
    capture.start(manifest.sample_rate, manifest.channels)
    out(_msg("enter_stop"))
    input_fn("")
    samples = capture.stop()
    finished = datetime.now(UTC).isoformat()
    report = analyze(
        samples, manifest.sample_rate, manifest.bit_depth, manifest.channels, thresholds
    )
    take = session.next_take_number(directory, manifest.speaker_id, manifest.session_id, prompt.id)
    filename = session.take_name(manifest.speaker_id, manifest.session_id, prompt.id, take)
    wav_path = directory / filename
    session.write_wav(wav_path, samples, manifest.sample_rate)
    metadata: dict[str, object] = {
        "prompt_id": prompt.id,
        "prompt_text": prompt.text,
        "category": prompt.category,
        "take": take,
        "started_at": started,
        "finished_at": finished,
        "sample_rate": manifest.sample_rate,
        "bit_depth": manifest.bit_depth,
        "channels": manifest.channels,
        "device": {"mic": manifest.mic, "interface": manifest.interface},
        "qc": report.to_dict(),
    }
    session.write_sidecar(session.sidecar_path(wav_path), metadata)
    return samples, report, filename


def _menu(
    capture: AudioCapture,
    samples: NDArray[np.float64],
    manifest: SessionManifest,
    input_fn: Callable[[str], str],
    out: Callable[[str], None],
) -> str:
    """Show the action menu and return accept / retake / skip / quit."""
    while True:
        out(_msg("menu"))
        key = input_fn("> ").strip().lower()
        if key == "p":
            capture.play(samples, manifest.sample_rate)
            continue
        if key in _ACTIONS:
            return _ACTIONS[key]
        out(_msg("unknown"))


def run_session(
    prompts: list[Prompt],
    manifest: SessionManifest,
    directory: Path,
    capture: AudioCapture,
    *,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] | None = None,
    thresholds: QCThresholds | None = None,
) -> int:
    """Run the interactive recording loop over a prompt list.

    Args:
        prompts: Prompts to record, in order.
        manifest: Session identity and format.
        directory: Session directory for WAVs, sidecars, and progress.
        capture: Audio device (real or fake).
        input_fn: Key reader; defaults to builtin ``input``.
        output_fn: Line writer; defaults to writing stdout.
        thresholds: QC thresholds; defaults to ``QCThresholds()``.

    Returns:
        The number of accepted takes at the end of the session.
    """
    out = output_fn if output_fn is not None else _stdout_line
    session.save_manifest(directory, manifest)
    accepted = session.load_progress(directory)
    total = len(prompts)
    for index, prompt in enumerate(prompts, start=1):
        if prompt.id in accepted:
            out(f"[{index}/{total}] {prompt.id}: {_msg('skipped_accepted')}")
            continue
        while True:
            out(f"\n[{index}/{total}] {prompt.id} ({prompt.category})")
            out(prompt.text)
            samples, report, filename = _record_take(
                prompt, manifest, directory, capture, input_fn, out, thresholds
            )
            _show_qc(report, out)
            action = _menu(capture, samples, manifest, input_fn, out)
            if action == "accept":
                accepted[prompt.id] = filename
                session.save_progress(directory, accepted)
                out(_msg("accepted"))
                break
            if action == "skip":
                out(_msg("skipped"))
                break
            if action == "quit":
                out(_msg("bye"))
                return len(accepted)
            out(_msg("retake"))
    out(_msg("bye"))
    return len(accepted)


def _stdout_line(text: str) -> None:
    """Write one line to stdout."""
    sys.stdout.write(text + "\n")


def main(argv: list[str] | None = None) -> int:
    """Run the recorder CLI.

    Args:
        argv: Command-line arguments; defaults to ``sys.argv[1:]``.

    Returns:
        Process exit code: 0 on success, 1 on input or capture errors.
    """
    parser = argparse.ArgumentParser(
        prog="multivoice-record", description="MultiVoice pilot recorder"
    )
    parser.add_argument("--prompts", type=Path, default=Path("data/recording/tg/prompts"))
    parser.add_argument("--session-dir", type=Path, required=True)
    parser.add_argument("--speaker", required=True)
    parser.add_argument("--session", required=True)
    parser.add_argument("--mic", default="")
    parser.add_argument("--interface", default="")
    parser.add_argument("--room", default="")
    parser.add_argument("--date", default=None)
    parser.add_argument("--prompt-set-version", default="draft")
    args = parser.parse_args(argv)
    prompts = load_prompts(args.prompts)
    if not prompts:
        sys.stderr.write(f"no prompts found in {args.prompts}\n")
        return 1
    date = args.date if args.date is not None else datetime.now(UTC).date().isoformat()
    manifest = SessionManifest(
        speaker_id=args.speaker,
        session_id=args.session,
        mic=args.mic,
        interface=args.interface,
        room=args.room,
        date=date,
        prompt_set_version=args.prompt_set_version,
    )
    try:
        capture = SounddeviceCapture()
    except CaptureError as exc:
        sys.stderr.write(f"{exc}\n")
        return 1
    run_session(prompts, manifest, args.session_dir, capture)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
