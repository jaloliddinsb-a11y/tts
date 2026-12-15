"""Interactive terminal recorder for MultiVoice pilot voices.

The loop shows each prompt, records on Enter and stops on Enter, runs
immediate QC with Russian and English messages, and offers accept /
re-take / skip / play back / quit. Audio capture goes through the
:class:`AudioCapture` protocol; the real implementation imports
``sounddevice`` lazily so tests and CI run without PortAudio by injecting
a fake device.

Every take is kept on disk (WAV plus sidecar) together with its decision,
including re-takes and skipped takes; only takes accepted in
``progress.json`` count, and ``--export-accepted`` copies exactly those.
A session directory is meant to be reused across days: running the same
command again resumes after the last accepted prompt.
"""

import argparse
import re
import sys
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from multivoice_recorder import session
from multivoice_recorder.errors import CaptureError, InvalidAudioError, SessionError
from multivoice_recorder.qc import CheckResult, QCReport, QCThresholds, Status, analyze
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
    "failure_menu": (
        "[r] повторить  [q] выход",
        "[r] retry  [q] quit",
    ),
    "accepted": ("Принято.", "Accepted."),
    "retake": ("Переснимаем.", "Re-taking."),
    "skipped": (
        "Пропущено (файлы дубля сохранены, в экспорт не попадут).",
        "Skipped (take files kept; not exported).",
    ),
    "bye": ("Сессия завершена.", "Session finished."),
    "unknown": ("Неизвестная клавиша.", "Unknown key."),
    "qc_header": ("Контроль качества:", "Quality control:"),
    "skipped_accepted": ("уже принято, пропуск", "already accepted, skipping"),
    "cannot_accept": (
        "Этот дубль нельзя принять: при записи были сбои. Переснимите.",
        "This take cannot be accepted: the capture had dropouts. Re-take it.",
    ),
    "no_audio": (
        "Звук не записан: проверьте устройство ввода (--device).",
        "No audio was captured: check the input device (--device).",
    ),
}
_STATUS_RU: dict[Status, str] = {"pass": "ОК", "warn": "ВНИМАНИЕ", "fail": "ОШИБКА"}
_STATUS_EN: dict[Status, str] = {"pass": "PASS", "warn": "WARN", "fail": "FAIL"}
_ACTIONS: dict[str, str] = {"a": "accept", "r": "retake", "s": "skip", "q": "quit"}
_SUBTYPE_BITS: dict[str, int] = {"PCM_16": 16, "PCM_24": 24, "PCM_32": 32}

TSV_HEADER = ("id", "text", "category", "source", "license")
_ID_PARTS_RE = re.compile(r"tg-(?P<category>[a-z][a-z_]*)-[0-9]{4}")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")
_MAX_TSV_ERRORS = 10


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


@dataclass(frozen=True)
class CaptureResult:
    """What a capture device returns when recording stops.

    Attributes:
        samples: Captured samples as float64 in [-1, 1], shape ``(n,)``
            for mono or ``(n, channels)``.
        issues: Backend-reported faults such as input overflow; any entry
            means audio may be missing and the take is failed.
        stream: Facts about the negotiated stream and device (name, rate,
            channels, sample format, latency); free-form, stored in the
            sidecar separately from the WAV encoding.
    """

    samples: NDArray[np.float64]
    issues: tuple[str, ...] = ()
    stream: dict[str, object] | None = None


class AudioCapture(Protocol):
    """Minimal audio device interface used by the recording loop."""

    def start(self, sample_rate: int, channels: int) -> None:
        """Begin capturing audio."""
        ...

    def stop(self) -> CaptureResult:
        """Stop capturing, release the stream, and return what was recorded."""
        ...

    def abort(self) -> None:
        """Release the stream after an error or interrupt; must be idempotent."""
        ...

    def play(self, samples: NDArray[np.float64], sample_rate: int) -> None:
        """Play samples back to the speaker."""
        ...


def _bilingual_error(ru: str, en: str, exc: BaseException) -> CaptureError:
    """Build a CaptureError with Russian and English text and the backend cause."""
    return CaptureError(f"{en} / {ru}: {exc}")


class SounddeviceCapture:
    """AudioCapture backed by sounddevice (the ``capture`` extra).

    The stream is opened as float32 (PortAudio does not offer float64
    streams); frames are buffered as float32 and converted to float64 for
    QC and writing. Callback status flags (input overflow and friends) are
    collected and returned in :class:`CaptureResult.issues`.
    """

    def __init__(self, device: int | str | None = None) -> None:
        """Import sounddevice lazily and prepare empty buffers.

        Args:
            device: Input device index or (partial) name; None selects the
                system default input.

        Raises:
            CaptureError: If sounddevice or PortAudio is not available.
        """
        try:
            import sounddevice as sd
        except (ImportError, OSError) as exc:
            raise CaptureError(
                "sounddevice/PortAudio unavailable; install multivoice-recorder[capture] "
                "/ sounddevice/PortAudio недоступны; установите multivoice-recorder[capture]"
            ) from exc
        # sounddevice ships no type stubs; its handles are dynamically typed.
        self._sd: Any = sd
        self._device = device
        self._stream: Any = None
        self._frames: list[NDArray[np.float32]] = []
        self._flags: list[str] = []
        self._facts: dict[str, object] = {}

    def input_devices(self) -> list[str]:
        """Return one line per input device: index, name, host API, channels."""
        lines = []
        for index, info in enumerate(self._sd.query_devices()):
            if info["max_input_channels"] > 0:
                api = self._sd.query_hostapis(info["hostapi"])["name"]
                lines.append(
                    f"{index}: {info['name']} [{api}] {info['max_input_channels']} in, "
                    f"default {info['default_samplerate']:.0f} Hz"
                )
        return lines

    def _errors(self) -> tuple[type[BaseException], ...]:
        """Exception types that mean the audio backend failed."""
        return (self._sd.PortAudioError, ValueError, OSError)

    def _stream_facts(self, stream: Any) -> dict[str, object]:
        """Describe the negotiated stream; hardware bit depth is not exposed."""
        facts: dict[str, object] = {
            "requested_device": self._device,
            "sample_rate": float(stream.samplerate),
            "channels": int(stream.channels),
            "sample_format": "float32",
            "hardware_bit_depth": None,
            "hardware_bit_depth_note": "not reported by PortAudio",
            "latency_s": float(stream.latency),
        }
        try:
            index = stream.device
            index = index[0] if isinstance(index, (tuple, list)) else index
            info = self._sd.query_devices(index)
            facts["device_index"] = int(index)
            facts["device_name"] = str(info["name"])
            facts["device_default_sample_rate"] = float(info["default_samplerate"])
            facts["device_max_input_channels"] = int(info["max_input_channels"])
            facts["host_api"] = str(self._sd.query_hostapis(info["hostapi"])["name"])
        except (self._sd.PortAudioError, OSError, ValueError, KeyError, TypeError, IndexError):
            facts["device_name"] = "unknown"
        return facts

    def start(self, sample_rate: int, channels: int) -> None:
        """Open a float32 input stream and collect callback frames.

        Raises:
            CaptureError: If the device cannot be opened or started.
        """
        self.abort()
        self._frames = []
        self._flags = []

        def callback(
            indata: NDArray[np.float32], frames: int, time_info: object, status: Any
        ) -> None:
            """Buffer one callback block and remember any status flags."""
            if status:
                self._flags.append(str(status))
            self._frames.append(indata.copy())

        try:
            stream = self._sd.InputStream(
                device=self._device,
                samplerate=sample_rate,
                channels=channels,
                dtype="float32",
                callback=callback,
            )
        except self._errors() as exc:
            raise _bilingual_error(
                "не удалось открыть устройство ввода", "cannot open the input device", exc
            ) from exc
        self._stream = stream
        self._facts = self._stream_facts(stream)
        try:
            stream.start()
        except self._errors() as exc:
            self.abort()
            raise _bilingual_error(
                "не удалось начать запись", "cannot start recording", exc
            ) from exc

    def stop(self) -> CaptureResult:
        """Stop and close the stream and return the captured samples.

        Raises:
            CaptureError: If no recording is running or the backend fails.
        """
        stream = self._stream
        if stream is None:
            raise CaptureError("not recording / запись не идёт")
        facts = self._facts
        try:
            stream.stop()
        except self._errors() as exc:
            self.abort()
            raise _bilingual_error("сбой остановки записи", "cannot stop recording", exc) from exc
        self._release(stream, stop_first=False)
        counts = Counter(self._flags)
        issues = tuple(f"{flag} x{count}" for flag, count in sorted(counts.items()))
        if not self._frames:
            return CaptureResult(np.zeros(0, dtype=np.float64), issues, facts)
        data = np.concatenate(self._frames, axis=0).astype(np.float64)
        if data.ndim == 2 and data.shape[1] == 1:
            data = data[:, 0]
        return CaptureResult(data, issues, facts)

    def abort(self) -> None:
        """Close the stream if open; never raises."""
        stream, self._stream = self._stream, None
        if stream is not None:
            self._release(stream, stop_first=True)

    def _release(self, stream: Any, *, stop_first: bool) -> None:
        """Stop (optionally) and close a stream, ignoring backend errors."""
        self._stream = None
        actions = (stream.stop, stream.close) if stop_first else (stream.close,)
        for action in actions:
            try:
                action()
            except self._errors():
                continue

    def play(self, samples: NDArray[np.float64], sample_rate: int) -> None:
        """Play samples and block until playback finishes.

        Raises:
            CaptureError: If playback fails.
        """
        try:
            self._sd.play(samples.astype(np.float32), sample_rate)
            self._sd.wait()
        except self._errors() as exc:
            raise _bilingual_error("сбой воспроизведения", "playback failed", exc) from exc


def _tsv_problems(path: Path) -> tuple[list[Prompt], list[str]]:
    """Parse one TSV with the strict rules; return prompts and problems."""
    problems: list[str] = []
    prompts: list[Prompt] = []
    try:
        content = path.read_bytes().decode("utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return [], [f"{path.name}: cannot read as UTF-8: {exc}"]
    if "\r" in content:
        problems.append(f"{path.name}: carriage returns found; use LF line endings")
    lines = content.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    if not lines or lines[0].split("\t") != list(TSV_HEADER):
        return [], [*problems, f"{path.name}: line 1: header must be {'<TAB>'.join(TSV_HEADER)}"]
    for number, line in enumerate(lines[1:], start=2):
        where = f"{path.name}: line {number}"
        if line == "":
            continue
        fields = line.split("\t")
        if len(fields) != len(TSV_HEADER):
            problems.append(f"{where}: expected {len(TSV_HEADER)} columns, got {len(fields)}")
            continue
        if any(
            not field or field != field.strip() or _CONTROL_RE.search(field) for field in fields
        ):
            problems.append(f"{where}: empty field, surrounding whitespace, or control character")
            continue
        prompt_id, text, category = fields[0], fields[1], fields[2]
        match = _ID_PARTS_RE.fullmatch(prompt_id)
        if match is None:
            problems.append(f"{where}: id {prompt_id!r} must match tg-<category>-NNNN")
        elif match.group("category") != category:
            problems.append(f"{where}: id {prompt_id!r} does not match category {category!r}")
        else:
            prompts.append(Prompt(id=prompt_id, text=text, category=category))
    return prompts, problems


def load_prompts(directory: Path) -> list[Prompt]:
    """Read and strictly validate prompts from every TSV in a directory.

    The rules mirror the corpus validator (``scripts/prompt_coverage.py``)
    but are stricter about whitespace so that a validated id can never turn
    into a different progress key or filename: exact header, five
    non-empty tab-separated fields without surrounding whitespace or
    control characters, ``id`` of the form ``tg-<category>-NNNN`` whose
    category equals the category column, ids unique across files. Content
    rules (word counts, alphabet, duplicates after normalization) remain
    the validator's job.

    Args:
        directory: Directory of per-category prompt TSV files.

    Returns:
        Prompts in file then line order; empty if there are no TSV files.

    Raises:
        SessionError: Listing up to ten problems found.
    """
    prompts: list[Prompt] = []
    problems: list[str] = []
    seen: set[str] = set()
    for path in sorted(directory.glob("*.tsv")):
        found, issues = _tsv_problems(path)
        problems.extend(issues)
        for prompt in found:
            if prompt.id in seen:
                problems.append(f"{path.name}: duplicate id {prompt.id}")
            seen.add(prompt.id)
            prompts.append(prompt)
    if problems:
        shown = "\n".join(problems[:_MAX_TSV_ERRORS])
        more = (
            f"\n(+{len(problems) - _MAX_TSV_ERRORS} more)"
            if len(problems) > _MAX_TSV_ERRORS
            else ""
        )
        raise SessionError(f"invalid prompt files / некорректные файлы фраз:\n{shown}{more}")
    return prompts


def _msg(key: str) -> str:
    """Return a bilingual (Russian then English) message."""
    ru, en = MESSAGES[key]
    return f"{ru}\n{en}"


def _show_qc(
    report: QCReport, stream: dict[str, object] | None, out: Callable[[str], None]
) -> None:
    """Print the input facts, QC summary, and each check in both languages."""
    out(_msg("qc_header"))
    if stream:
        out(
            f"Input / Вход: {stream.get('device_name', '?')}, {stream.get('sample_rate')} Hz, "
            f"{stream.get('channels')} ch, {stream.get('sample_format')} "
            f"(device bit depth unknown / разрядность устройства неизвестна)"
        )
    out(f"QC: {_STATUS_RU[report.status]} / {_STATUS_EN[report.status]}")
    for check in report.checks:
        out(f"  [{check.status}] {check.name}: {check.detail}")
        if check.detail_ru:
            out(f"         {check.detail_ru}")


@dataclass
class _Take:
    """One recorded take on disk, kept for the menu and decision update."""

    samples: NDArray[np.float64]
    report: QCReport
    filename: str
    sidecar: Path
    metadata: dict[str, object]
    stream: dict[str, object]
    failed: bool
    sample_rate: int


def _record_take(
    prompt: Prompt,
    manifest: SessionManifest,
    directory: Path,
    capture: AudioCapture,
    input_fn: Callable[[str], str],
    out: Callable[[str], None],
    thresholds: QCThresholds | None,
) -> _Take:
    """Record one take, write WAV and sidecar atomically, and run QC.

    Raises:
        CaptureError: If the device fails or captures nothing.
        InvalidAudioError: If the audio is non-finite or malformed.
        SessionError: If the written files fail verification.
        OSError: If the disk write fails.
    """
    out(_msg("enter_start"))
    input_fn("")
    started = datetime.now(UTC).isoformat()
    try:
        capture.start(manifest.sample_rate, manifest.channels)
        out(_msg("enter_stop"))
        input_fn("")
        result = capture.stop()
    except BaseException:
        capture.abort()
        raise
    finished = datetime.now(UTC).isoformat()
    if result.samples.size == 0:
        ru, en = MESSAGES["no_audio"]
        raise CaptureError(f"{en} / {ru}")
    samples = session.check_samples(result.samples)
    channels = 1 if samples.ndim == 1 else int(samples.shape[1])
    stream = dict(result.stream or {})
    rate_value = stream.get("sample_rate", manifest.sample_rate)
    sample_rate = int(rate_value) if isinstance(rate_value, (int, float)) else manifest.sample_rate

    take, wav_path, sidecar = session.reserve_take(
        directory, manifest.speaker_id, manifest.session_id, prompt.id
    )
    wav_facts = session.write_wav(wav_path, samples, sample_rate)
    subtype = str(wav_facts["subtype"])
    report = analyze(samples, sample_rate, _SUBTYPE_BITS.get(subtype), channels, thresholds)
    failed = bool(result.issues)
    if failed:
        flags = ", ".join(result.issues)
        report = replace(
            report,
            checks=[
                *report.checks,
                CheckResult(
                    "capture",
                    "fail",
                    f"input dropouts reported ({flags}); audio may be missing",
                    f"сбои при записи ({flags}); часть звука могла потеряться",
                ),
            ],
        )
    metadata: dict[str, object] = {
        "schema_version": 1,
        "prompt_id": prompt.id,
        "prompt_text": prompt.text,
        "category": prompt.category,
        "take": take,
        "started_at": started,
        "finished_at": finished,
        "speaker_id": manifest.speaker_id,
        "session_id": manifest.session_id,
        "room": manifest.room,
        "device": {"mic": manifest.mic, "interface": manifest.interface},
        "stream": stream,
        "wav": wav_facts,
        "capture_issues": list(result.issues),
        "qc": report.to_dict(),
        "decision": "pending",
    }
    session.write_sidecar(sidecar, metadata)
    return _Take(samples, report, wav_path.name, sidecar, metadata, stream, failed, sample_rate)


def _decide(take: _Take, decision: str) -> None:
    """Record the operator's decision in the take's sidecar."""
    take.metadata["decision"] = decision
    take.metadata["decided_at"] = datetime.now(UTC).isoformat()
    session.write_sidecar(take.sidecar, take.metadata)


def _menu(
    capture: AudioCapture,
    take: _Take,
    input_fn: Callable[[str], str],
    out: Callable[[str], None],
) -> str:
    """Show the action menu and return accept / retake / skip / quit."""
    while True:
        out(_msg("menu"))
        key = input_fn("> ").strip().lower()
        if key == "p":
            try:
                capture.play(take.samples, take.sample_rate)
            except CaptureError as exc:
                out(str(exc))
            continue
        if key == "a" and take.failed:
            out(_msg("cannot_accept"))
            continue
        if key in _ACTIONS:
            return _ACTIONS[key]
        out(_msg("unknown"))


def _failure_menu(input_fn: Callable[[str], str], out: Callable[[str], None]) -> bool:
    """Ask whether to retry after a failed take; return True to retry."""
    while True:
        out(_msg("failure_menu"))
        key = input_fn("> ").strip().lower()
        if key == "r":
            return True
        if key == "q":
            return False
        out(_msg("unknown"))


def _prepare_session(
    prompts: list[Prompt], manifest: SessionManifest, directory: Path, out: Callable[[str], None]
) -> dict[str, str]:
    """Validate the directory against the request before anything is written.

    Returns the verified accepted-take mapping.
    """
    expected = session.prompt_fingerprint((p.id, p.text) for p in prompts)
    if manifest.prompt_fingerprint != expected:
        raise SessionError("manifest prompt_fingerprint does not match the prompts given")
    texts = {p.id: p.text for p in prompts}
    if len(texts) != len(prompts):
        raise SessionError("duplicate prompt ids in the prompt list")
    if session.manifest_path(directory).exists():
        stored = session.load_manifest(directory)
        session.check_resume_identity(stored, manifest)
        for name in ("mic", "interface", "room"):
            if getattr(stored, name) != getattr(manifest, name):
                out(
                    f"Note / Примечание: {name} differs from the first sitting "
                    f"({getattr(stored, name)!r} -> {getattr(manifest, name)!r}); "
                    f"recorded per take / записывается для каждого дубля"
                )
        accepted = session.load_progress(directory)
        session.verify_accepted(directory, stored, accepted, texts)
        return accepted
    if session.progress_path(directory).exists() and session.load_progress(directory):
        raise SessionError(
            "progress.json exists but session.json is missing; restore the manifest "
            "/ есть progress.json, но нет session.json: восстановите манифест"
        )
    session.save_manifest(directory, manifest)
    return {}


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

    The directory is locked against a second recorder, then the existing
    manifest (if any) and accepted takes are verified before any audio is
    recorded or any file is rewritten. A mismatching speaker, session,
    prompt set or format, or accepted takes whose files or text no longer
    match, abort with :class:`SessionError`. The manifest (and its original
    date) is never overwritten on resume.

    Args:
        prompts: Prompts to record, in order.
        manifest: Session identity and this sitting's equipment.
        directory: Session directory for WAVs, sidecars, and progress.
        capture: Audio device (real or fake).
        input_fn: Key reader; defaults to builtin ``input``.
        output_fn: Line writer; defaults to writing stdout.
        thresholds: QC thresholds; defaults to ``QCThresholds()``.

    Returns:
        The number of accepted takes at the end of the session.

    Raises:
        SessionError: If the directory is locked or does not match.
    """
    out = output_fn if output_fn is not None else _stdout_line
    with session.session_lock(directory):
        session.remove_stale_temp_files(directory)
        accepted = _prepare_session(prompts, manifest, directory, out)
        total = len(prompts)
        out(f"Accepted / Принято: {len(accepted)} / {total}")
        for index, prompt in enumerate(prompts, start=1):
            if prompt.id in accepted:
                out(f"[{index}/{total}] {prompt.id}: {_msg('skipped_accepted')}")
                continue
            while True:
                out(f"\n[{index}/{total}] {prompt.id} ({prompt.category})")
                out(prompt.text)
                try:
                    take = _record_take(
                        prompt, manifest, directory, capture, input_fn, out, thresholds
                    )
                except (CaptureError, InvalidAudioError, SessionError, OSError) as exc:
                    out(f"Error / Ошибка: {exc}")
                    if _failure_menu(input_fn, out):
                        continue
                    out(_msg("bye"))
                    return len(accepted)
                _show_qc(take.report, take.stream, out)
                action = _menu(capture, take, input_fn, out)
                if action == "accept":
                    accepted[prompt.id] = take.filename
                    session.save_progress(directory, accepted)
                    _decide(take, "accepted")
                    out(_msg("accepted"))
                    break
                if action == "skip":
                    _decide(take, "skipped")
                    out(_msg("skipped"))
                    break
                if action == "quit":
                    _decide(take, "quit")
                    out(_msg("bye"))
                    return len(accepted)
                _decide(take, "retake")
                out(_msg("retake"))
        out(_msg("bye"))
        return len(accepted)


def _stdout_line(text: str) -> None:
    """Write one line to stdout."""
    sys.stdout.write(text + "\n")


def _parse_device(value: str | None) -> int | str | None:
    """Interpret ``--device``: digits mean an index, anything else a name."""
    if value is None:
        return None
    return int(value) if value.isdigit() else value


def _build_parser() -> argparse.ArgumentParser:
    """Create the command-line parser."""
    parser = argparse.ArgumentParser(
        prog="multivoice-record", description="MultiVoice pilot recorder"
    )
    parser.add_argument("--prompts", type=Path, default=Path("data/recording/tg/prompts"))
    parser.add_argument("--session-dir", type=Path)
    parser.add_argument("--speaker")
    parser.add_argument("--session")
    parser.add_argument("--mic", default=None)
    parser.add_argument("--interface", default=None)
    parser.add_argument("--room", default=None)
    parser.add_argument("--date", default=None, help="date of the first sitting, YYYY-MM-DD")
    parser.add_argument("--prompt-set-version", default="draft")
    parser.add_argument("--device", default=None, help="input device index or name")
    parser.add_argument("--list-devices", action="store_true", help="list input devices and exit")
    parser.add_argument(
        "--export-accepted",
        type=Path,
        metavar="DEST",
        help="copy accepted takes only (WAV + sidecar) to DEST and exit",
    )
    defaults = QCThresholds()
    parser.add_argument(
        "--min-leading-silence", type=float, default=defaults.min_leading_silence_s, metavar="S"
    )
    parser.add_argument(
        "--min-trailing-silence", type=float, default=defaults.min_trailing_silence_s, metavar="S"
    )
    return parser


def _build_manifest(
    args: argparse.Namespace, directory: Path, prompts: list[Prompt]
) -> SessionManifest:
    """Build the manifest, inheriting date and equipment from an existing session."""
    stored = session.load_manifest(directory) if session.manifest_path(directory).exists() else None
    date = stored.date if stored else (args.date or datetime.now(UTC).date().isoformat())

    def pick(name: str) -> str:
        value = getattr(args, name)
        if value is not None:
            return str(value)
        return getattr(stored, name) if stored else ""

    return SessionManifest(
        speaker_id=args.speaker,
        session_id=args.session,
        mic=pick("mic"),
        interface=pick("interface"),
        room=pick("room"),
        date=date,
        prompt_set_version=args.prompt_set_version,
        prompt_fingerprint=session.prompt_fingerprint((p.id, p.text) for p in prompts),
    )


def main(argv: list[str] | None = None) -> int:
    """Run the recorder CLI.

    Args:
        argv: Command-line arguments; defaults to ``sys.argv[1:]``.

    Returns:
        Process exit code: 0 on success, 1 on input, session or capture
        errors, 130 when interrupted.
    """
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        return _run(parser, args)
    except (SessionError, CaptureError) as exc:
        sys.stderr.write(f"{exc}\n")
        return 1
    except KeyboardInterrupt:
        sys.stderr.write("\nInterrupted; progress is saved / Прервано; прогресс сохранён\n")
        return 130
    except EOFError:
        sys.stderr.write("Input closed / Ввод закрыт\n")
        return 1


def _run(parser: argparse.ArgumentParser, args: argparse.Namespace) -> int:
    """Dispatch the selected mode."""
    if args.list_devices:
        for line in SounddeviceCapture().input_devices():
            sys.stdout.write(line + "\n")
        return 0
    if args.session_dir is None:
        parser.error("--session-dir is required")
    if args.export_accepted is not None:
        count = session.export_accepted(args.session_dir, args.export_accepted)
        sys.stdout.write(f"Exported {count} accepted takes to {args.export_accepted}\n")
        return 0
    if args.speaker is None or args.session is None:
        parser.error("--speaker and --session are required")
    session.validate_label("speaker", args.speaker)
    session.validate_label("session", args.session)
    prompts = load_prompts(args.prompts)
    if not prompts:
        sys.stderr.write(f"no prompts found in {args.prompts}\n")
        return 1
    manifest = _build_manifest(args, args.session_dir, prompts)
    thresholds = QCThresholds(
        min_leading_silence_s=args.min_leading_silence,
        min_trailing_silence_s=args.min_trailing_silence,
    )
    capture = SounddeviceCapture(_parse_device(args.device))
    run_session(prompts, manifest, args.session_dir, capture, thresholds=thresholds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
