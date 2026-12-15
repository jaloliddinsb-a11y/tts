"""Session manifests, take naming, metadata sidecars, and resumable progress.

A session lives in one directory holding ``session.json`` (the manifest),
``progress.json`` (accepted takes), and one WAV plus one JSON sidecar per
take. One directory per speaker is meant to be reused across days: the
manifest keeps the identity and the original date, progress keeps the
accepted prompts, and every take records its own timestamps and equipment.

Integrity rules enforced here:

* Identifiers are validated before they touch a path (speaker and session
  labels are ``[A-Za-z0-9-]``, prompt ids are ``tg-<category>-NNNN``) and
  every path is checked to stay inside the session directory.
* Every file is written to a temporary file in the same directory, flushed,
  synced and published with ``os.replace``; a crash leaves either the old
  or the new file, never a truncated one.
* Take names are reserved exclusively (WAV and JSON) so nothing is ever
  overwritten; both names count when choosing the next take number.
* One recorder per session directory, enforced by a lock file.
* Acceptance is stored in ``progress.json`` only after both the WAV and
  the sidecar are complete and verified.

Takes are 48 kHz / 24-bit PCM WAV via ``soundfile``, imported lazily so
importing this module never needs the native library.
"""

import hashlib
import json
import os
import re
import socket
import time
import uuid
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass, fields
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from multivoice_recorder.errors import InvalidAudioError, SessionError

SAMPLE_RATE = 48000
BIT_DEPTH = 24
CHANNELS = 1
WAV_SUBTYPE = "PCM_24"

MANIFEST_NAME = "session.json"
PROGRESS_NAME = "progress.json"
LOCK_NAME = ".session.lock"
TEMP_PREFIX = ".tmp-"

_LABEL_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9-]{0,31}")
_PROMPT_ID_RE = re.compile(r"tg-[a-z][a-z_]*-[0-9]{4}")
_PCM24_MAX = 1.0 - 2.0**-23


def validate_label(kind: str, value: str) -> str:
    """Return a speaker or session label if it is safe for filenames.

    Args:
        kind: What the label is (``speaker`` or ``session``), for messages.
        value: The label; 1-32 characters of ``A-Z a-z 0-9 -``, starting
            with a letter or digit. Underscores are excluded because they
            separate the filename fields.

    Raises:
        SessionError: If the label is empty, too long, or has other characters.
    """
    if not _LABEL_RE.fullmatch(value):
        raise SessionError(
            f"invalid {kind} label {value!r}: use 1-32 characters from A-Z a-z 0-9 and '-' "
            f"/ недопустимая метка {kind}: 1-32 символа из A-Z a-z 0-9 и '-'"
        )
    return value


def validate_prompt_id(value: str) -> str:
    """Return a prompt id if it matches ``tg-<category>-NNNN``.

    Raises:
        SessionError: If the id has any other shape.
    """
    if not _PROMPT_ID_RE.fullmatch(value):
        raise SessionError(
            f"invalid prompt id {value!r}: expected tg-<category>-NNNN "
            f"/ недопустимый id фразы: ожидается tg-<category>-NNNN"
        )
    return value


@dataclass(frozen=True)
class SessionManifest:
    """Identity and format of one recording session.

    Attributes:
        speaker_id: Short speaker label used in take filenames.
        session_id: Short session label used in take filenames.
        mic: Microphone description as entered by the operator.
        interface: Audio interface description as entered by the operator.
        room: Recording room description.
        date: Date of the first sitting (ISO 8601); kept on resume.
        prompt_set_version: Version tag of the prompt set being recorded.
        prompt_fingerprint: SHA-256 over all prompt ids and texts; a
            resume with a different prompt set is refused.
        sample_rate: Required sample rate in Hz.
        bit_depth: WAV bit depth.
        channels: Capture channel count.
    """

    speaker_id: str
    session_id: str
    mic: str
    interface: str
    room: str
    date: str
    prompt_set_version: str
    prompt_fingerprint: str
    sample_rate: int = SAMPLE_RATE
    bit_depth: int = BIT_DEPTH
    channels: int = CHANNELS

    def __post_init__(self) -> None:
        """Validate identifiers and the date."""
        validate_label("speaker", self.speaker_id)
        validate_label("session", self.session_id)
        try:
            date.fromisoformat(self.date)
        except ValueError as exc:
            raise SessionError(f"invalid session date {self.date!r}: expected YYYY-MM-DD") from exc
        if not self.prompt_fingerprint:
            raise SessionError("manifest has no prompt_fingerprint")


def prompt_fingerprint(prompts: Iterable[tuple[str, str]]) -> str:
    """Return a stable SHA-256 over ``(id, text)`` pairs, independent of order."""
    digest = hashlib.sha256()
    for prompt_id, text in sorted(prompts):
        digest.update(f"{prompt_id}\t{text}\n".encode())
    return digest.hexdigest()


def take_name(speaker_id: str, session_id: str, prompt_id: str, take: int) -> str:
    """Return the canonical take filename.

    Args:
        speaker_id: Speaker label.
        session_id: Session label.
        prompt_id: Prompt id, e.g. ``tg-general-0001``.
        take: 1-based take number.

    Returns:
        ``<speaker>_<session>_<prompt-id>_take<NN>.wav``.

    Raises:
        SessionError: If a label or the id is unsafe or the take number
            is not positive.
    """
    validate_label("speaker", speaker_id)
    validate_label("session", session_id)
    validate_prompt_id(prompt_id)
    if take < 1:
        raise SessionError(f"take number must be positive, got {take}")
    return f"{speaker_id}_{session_id}_{prompt_id}_take{take:02d}.wav"


def safe_path(directory: Path, name: str) -> Path:
    """Return ``directory / name`` after checking that it stays inside.

    Args:
        directory: Session directory.
        name: A plain filename (no separators, no ``..``).

    Raises:
        SessionError: If the name is not a plain filename or the resolved
            path would leave the directory.
    """
    if not name or name in {".", ".."} or "/" in name or "\\" in name or "\x00" in name:
        raise SessionError(f"unsafe file name {name!r}")
    path = directory / name
    if path.resolve().parent != directory.resolve():
        raise SessionError(f"file name {name!r} leaves the session directory")
    return path


def manifest_path(directory: Path) -> Path:
    """Return the manifest file path inside a session directory."""
    return directory / MANIFEST_NAME


def progress_path(directory: Path) -> Path:
    """Return the progress file path inside a session directory."""
    return directory / PROGRESS_NAME


def sidecar_path(wav_path: Path) -> Path:
    """Return the JSON sidecar path for a take WAV."""
    return wav_path.with_suffix(".json")


# --- atomic file helpers ---------------------------------------------------


def dump_json(data: object) -> str:
    """Serialize to strict JSON (no NaN/Infinity), UTF-8 friendly, trailing newline.

    Raises:
        SessionError: If the data contains non-finite floats or unsupported types.
    """
    try:
        return json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    except (ValueError, TypeError) as exc:
        raise SessionError(f"cannot serialize metadata as JSON: {exc}") from exc


def _fsync_directory(directory: Path) -> None:
    """Flush a directory entry to disk where the platform supports it."""
    if os.name != "posix":
        return
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def temp_path(final: Path, suffix: str = "") -> Path:
    """Return a unique temporary path next to ``final``."""
    return final.parent / f"{TEMP_PREFIX}{uuid.uuid4().hex}{suffix}"


def _fsync_file(path: Path) -> None:
    """Flush a closed file's contents to disk."""
    fd = os.open(path, os.O_RDWR)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write a file atomically: temp file, flush, sync, ``os.replace``."""
    tmp = temp_path(path)
    try:
        with tmp.open("xb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    _fsync_directory(path.parent)


def atomic_write_text(path: Path, text: str) -> None:
    """Write UTF-8 text atomically."""
    atomic_write_bytes(path, text.encode("utf-8"))


def remove_stale_temp_files(directory: Path) -> int:
    """Delete leftover temporary files from an interrupted run.

    Only call while holding the session lock. Returns the number removed.
    """
    removed = 0
    for path in directory.glob(f"{TEMP_PREFIX}*"):
        path.unlink(missing_ok=True)
        removed += 1
    return removed


# --- locking ---------------------------------------------------------------


def _lock_is_stale(path: Path) -> bool:
    """Return True if the lock belongs to a dead process on this machine."""
    if os.name != "posix":
        return False
    try:
        info = json.loads(path.read_text(encoding="utf-8"))
        pid = int(info["pid"])
        host = str(info["host"])
    except (OSError, ValueError, KeyError, TypeError):
        return False
    if host != socket.gethostname() or pid == os.getpid():
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    except PermissionError:
        return False
    return False


@contextmanager
def session_lock(directory: Path) -> Iterator[None]:
    """Hold an exclusive lock on a session directory.

    A second recorder pointed at the same directory is refused. A lock left
    by a crashed process on this machine is taken over automatically; in
    any other case the message says which file to delete.

    Raises:
        SessionError: If another recorder holds the lock.
    """
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / LOCK_NAME
    for _ in range(2):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            break
        except FileExistsError:
            if _lock_is_stale(path):
                path.unlink(missing_ok=True)
                continue
            raise SessionError(
                f"session {directory} is in use by another recorder; if none is running, "
                f"delete {path} / сессия занята другим рекордером; если его нет, удалите {path}"
            ) from None
    else:
        raise SessionError(f"cannot lock session {directory}")
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        info = {"pid": os.getpid(), "host": socket.gethostname(), "since": time.time()}
        handle.write(json.dumps(info))
    try:
        yield
    finally:
        path.unlink(missing_ok=True)


# --- manifest and progress -------------------------------------------------


def save_manifest(directory: Path, manifest: SessionManifest) -> None:
    """Write the session manifest atomically, creating the directory if needed."""
    directory.mkdir(parents=True, exist_ok=True)
    atomic_write_text(manifest_path(directory), dump_json(asdict(manifest)))


def load_manifest(directory: Path) -> SessionManifest:
    """Read and validate the session manifest.

    Args:
        directory: Session directory containing ``session.json``.

    Returns:
        The parsed manifest.

    Raises:
        SessionError: If the file is missing, malformed, has unknown or
            missing keys, or contains unsafe identifiers.
    """
    path = manifest_path(directory)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise TypeError("manifest must be a JSON object")
        unknown = set(data) - {field.name for field in fields(SessionManifest)}
        if unknown:
            raise TypeError(f"unknown keys {sorted(unknown)}")
        return SessionManifest(**data)
    except SessionError:
        raise
    except (OSError, ValueError, TypeError) as exc:
        raise SessionError(f"cannot load session manifest {path}: {exc}") from exc


_RESUME_FIELDS = (
    "speaker_id",
    "session_id",
    "prompt_set_version",
    "prompt_fingerprint",
    "sample_rate",
    "bit_depth",
    "channels",
)


def check_resume_identity(stored: SessionManifest, requested: SessionManifest) -> None:
    """Refuse to resume a session under a different identity or prompt set.

    Speaker, session, prompt-set version and fingerprint, and the format
    must match. Date, microphone, interface and room may differ (a second
    day, another room); they are recorded per take.

    Raises:
        SessionError: Listing every mismatching field.
    """
    problems = [
        f"{name}: session has {getattr(stored, name)!r}, requested {getattr(requested, name)!r}"
        for name in _RESUME_FIELDS
        if getattr(stored, name) != getattr(requested, name)
    ]
    if problems:
        raise SessionError(
            "cannot resume: this directory belongs to a different speaker, session, "
            "or prompt set / нельзя продолжить: каталог принадлежит другому диктору, "
            "сессии или набору фраз: " + "; ".join(problems)
        )


def load_progress(directory: Path) -> dict[str, str]:
    """Return accepted takes as a prompt-id to filename mapping.

    Args:
        directory: Session directory; a missing progress file means an
            empty (fresh) session.

    Returns:
        Mapping of accepted prompt ids to their take filenames.

    Raises:
        SessionError: If the progress file is malformed or holds unsafe names.
    """
    path = progress_path(directory)
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SessionError(f"cannot load progress {path}: {exc}") from exc
    accepted = data.get("accepted", {}) if isinstance(data, dict) else None
    if not isinstance(accepted, dict):
        raise SessionError(f"progress {path}: 'accepted' must be an object")
    result: dict[str, str] = {}
    for key, value in accepted.items():
        validate_prompt_id(str(key))
        safe_path(directory, str(value))
        result[str(key)] = str(value)
    return result


def save_progress(directory: Path, accepted: Mapping[str, str]) -> None:
    """Persist accepted takes for resume (atomic)."""
    directory.mkdir(parents=True, exist_ok=True)
    atomic_write_text(progress_path(directory), dump_json({"accepted": dict(accepted)}))


# --- takes -----------------------------------------------------------------


def _take_pattern(speaker_id: str, session_id: str, prompt_id: str) -> re.Pattern[str]:
    """Return an anchored pattern matching this prompt's take files."""
    prefix = re.escape(f"{speaker_id}_{session_id}_{prompt_id}_take")
    return re.compile(prefix + r"(?P<number>[0-9]{2,})\.(?:wav|json)")


def next_take_number(directory: Path, speaker_id: str, session_id: str, prompt_id: str) -> int:
    """Return the next free take number for a prompt.

    Both WAV and JSON files count, so an orphaned sidecar is never reused.

    Args:
        directory: Session directory holding existing takes.
        speaker_id: Speaker label.
        session_id: Session label.
        prompt_id: Prompt id.

    Returns:
        One past the highest existing take number, or 1 when none exist.
    """
    take_name(speaker_id, session_id, prompt_id, 1)
    pattern = _take_pattern(speaker_id, session_id, prompt_id)
    highest = 0
    if directory.exists():
        for path in directory.iterdir():
            match = pattern.fullmatch(path.name)
            if match:
                highest = max(highest, int(match.group("number")))
    return highest + 1


def reserve_take(
    directory: Path, speaker_id: str, session_id: str, prompt_id: str
) -> tuple[int, Path, Path]:
    """Exclusively reserve the next take number (WAV and JSON names).

    Both files are created empty with ``O_EXCL``; the real content later
    replaces them atomically. Existing files are never touched.

    Returns:
        ``(take number, wav path, sidecar path)``.

    Raises:
        SessionError: If no free number can be reserved.
    """
    directory.mkdir(parents=True, exist_ok=True)
    start = next_take_number(directory, speaker_id, session_id, prompt_id)
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
    for number in range(start, start + 1000):
        wav = safe_path(directory, take_name(speaker_id, session_id, prompt_id, number))
        sidecar = sidecar_path(wav)
        try:
            os.close(os.open(sidecar, flags, 0o644))
        except FileExistsError:
            continue
        try:
            os.close(os.open(wav, flags, 0o644))
        except FileExistsError:
            sidecar.unlink(missing_ok=True)
            continue
        return number, wav, sidecar
    raise SessionError(f"cannot reserve a take name for {prompt_id}")


def write_sidecar(path: Path, metadata: Mapping[str, object]) -> None:
    """Write a take metadata sidecar as strict JSON (atomic)."""
    atomic_write_text(path, dump_json(dict(metadata)))


def read_sidecar(path: Path) -> dict[str, object]:
    """Read a take sidecar.

    Raises:
        SessionError: If it is missing, unreadable, or not a JSON object.
    """
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SessionError(f"cannot read sidecar {path.name}: {exc}") from exc
    if not isinstance(data, dict):
        raise SessionError(f"sidecar {path.name} is not a JSON object")
    return data


# --- WAV -------------------------------------------------------------------


def file_sha256(path: Path) -> str:
    """Return the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_wav(
    path: Path, sample_rate: int, channels: int, frames: int | None = None
) -> dict[str, object]:
    """Read back a WAV header and check it against the expected format.

    Args:
        path: WAV file to inspect.
        sample_rate: Expected sample rate.
        channels: Expected channel count.
        frames: Expected number of frames, if known.

    Returns:
        The container facts as written: format, subtype, rate, channels, frames.

    Raises:
        SessionError: If the file is unreadable or any property differs.
    """
    import soundfile as sf

    try:
        info = sf.info(path)
    except (OSError, RuntimeError) as exc:
        raise SessionError(f"cannot read WAV {path.name}: {exc}") from exc
    problems = []
    if info.format != "WAV":
        problems.append(f"format {info.format}")
    if info.subtype != WAV_SUBTYPE:
        problems.append(f"subtype {info.subtype}")
    if info.samplerate != sample_rate:
        problems.append(f"rate {info.samplerate}")
    if info.channels != channels:
        problems.append(f"channels {info.channels}")
    if frames is not None and info.frames != frames:
        problems.append(f"frames {info.frames} != {frames}")
    if problems:
        raise SessionError(f"WAV {path.name} is not as expected: " + ", ".join(problems))
    return {
        "format": info.format,
        "subtype": info.subtype,
        "sample_rate": int(info.samplerate),
        "channels": int(info.channels),
        "frames": int(info.frames),
    }


def check_samples(samples: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return samples as float64 after rejecting empty or non-finite data.

    Raises:
        InvalidAudioError: For empty, non-floating, non-finite, or
            not 1-D/2-D input.
    """
    array = np.asarray(samples)
    if array.dtype.kind != "f" or array.ndim not in (1, 2) or array.size == 0:
        raise InvalidAudioError("samples must be a non-empty float array, 1-D or 2-D")
    if not np.all(np.isfinite(array)):
        raise InvalidAudioError("samples contain NaN or infinity")
    return array.astype(np.float64, copy=False)


def write_wav(path: Path, samples: NDArray[np.float64], sample_rate: int) -> dict[str, object]:
    """Write a 24-bit PCM WAV atomically and verify what landed on disk.

    The audio is written to a temporary file next to ``path``, synced,
    read back (container, subtype, rate, channels, frames) and only then
    renamed over ``path``.

    Args:
        path: Destination WAV path (may already exist as a reservation).
        samples: Samples in [-1, 1], shape ``(n,)`` or ``(n, channels)``.
        sample_rate: Sample rate in Hz.

    Returns:
        The verified container facts plus ``sha256`` of the file.

    Raises:
        InvalidAudioError: If the samples are empty or non-finite.
        SessionError: If the written file does not match the request.
    """
    import soundfile as sf

    data = np.clip(check_samples(samples), -1.0, _PCM24_MAX)
    channels = 1 if data.ndim == 1 else int(data.shape[1])
    tmp = temp_path(path, ".wav")
    try:
        sf.write(tmp, data, sample_rate, subtype=WAV_SUBTYPE, format="WAV")
        _fsync_file(tmp)
        facts = verify_wav(tmp, sample_rate, channels, frames=int(data.shape[0]))
        facts["sha256"] = file_sha256(tmp)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    _fsync_directory(path.parent)
    return facts


def read_wav(path: Path) -> tuple[NDArray[np.float64], int]:
    """Read a WAV as float64 samples via soundfile (imported lazily).

    Args:
        path: Source WAV path.

    Returns:
        A tuple of the samples and the sample rate.
    """
    import soundfile as sf

    data, rate = sf.read(path, dtype="float64")
    return np.asarray(data, dtype=np.float64), int(rate)


# --- resume verification and export ----------------------------------------


def verify_accepted(
    directory: Path,
    manifest: SessionManifest,
    accepted: Mapping[str, str],
    prompt_texts: Mapping[str, str],
) -> None:
    """Check every accepted take against the files and the current prompts.

    Each accepted prompt must still exist with the same text, its file name
    must be a take of that prompt, and its WAV and sidecar must exist with
    a matching prompt id and text and a WAV in the session format.

    Raises:
        SessionError: Listing up to ten problems.
    """
    problems: list[str] = []
    for prompt_id, filename in sorted(accepted.items()):
        problem = _accepted_problem(directory, manifest, prompt_id, filename, prompt_texts)
        if problem:
            problems.append(f"{prompt_id}: {problem}")
    if problems:
        shown = "; ".join(problems[:10])
        more = f" (+{len(problems) - 10} more)" if len(problems) > 10 else ""
        raise SessionError(
            f"accepted takes do not match the files or the prompt set / принятые дубли не "
            f"совпадают с файлами или набором фраз: {shown}{more}"
        )


def _accepted_problem(
    directory: Path,
    manifest: SessionManifest,
    prompt_id: str,
    filename: str,
    prompt_texts: Mapping[str, str],
) -> str:
    """Return a description of what is wrong with one accepted take, or ''."""
    if prompt_id not in prompt_texts:
        return "prompt no longer in the prompt set"
    pattern = _take_pattern(manifest.speaker_id, manifest.session_id, prompt_id)
    match = pattern.fullmatch(filename)
    if match is None or not filename.endswith(".wav"):
        return f"{filename!r} is not a take of this prompt"
    wav = safe_path(directory, filename)
    sidecar = sidecar_path(wav)
    if not wav.is_file():
        return f"{filename} is missing"
    if not sidecar.is_file():
        return f"sidecar of {filename} is missing"
    try:
        meta = read_sidecar(sidecar)
        verify_wav(wav, manifest.sample_rate, manifest.channels)
    except SessionError as exc:
        return str(exc)
    if meta.get("prompt_id") != prompt_id or meta.get("prompt_text") != prompt_texts[prompt_id]:
        return f"text of {filename} differs from the current prompt"
    return ""


def export_accepted(directory: Path, destination: Path) -> int:
    """Copy only accepted takes (WAV + sidecar) plus the manifest to a new folder.

    Rejected, skipped and superseded takes stay in the session directory and
    are never exported. Each WAV is checked against the SHA-256 stored in
    its sidecar before it is copied.

    Args:
        directory: Session directory.
        destination: Folder to create; it must not exist or must be empty.

    Returns:
        The number of exported takes.

    Raises:
        SessionError: If the destination is not empty, a file is missing,
            or a WAV does not match its recorded hash.
    """
    manifest = load_manifest(directory)
    accepted = load_progress(directory)
    if destination.exists() and any(destination.iterdir()):
        raise SessionError(f"export destination {destination} is not empty")
    destination.mkdir(parents=True, exist_ok=True)
    if destination.resolve() == directory.resolve():
        raise SessionError("export destination must differ from the session directory")
    for prompt_id, filename in sorted(accepted.items()):
        wav = safe_path(directory, filename)
        sidecar = sidecar_path(wav)
        if not wav.is_file() or not sidecar.is_file():
            raise SessionError(f"{prompt_id}: take files are missing")
        wav_facts = read_sidecar(sidecar).get("wav")
        expected = wav_facts.get("sha256") if isinstance(wav_facts, dict) else None
        if expected != file_sha256(wav):
            raise SessionError(f"{filename} does not match the hash recorded in its sidecar")
        atomic_write_bytes(destination / wav.name, wav.read_bytes())
        atomic_write_bytes(destination / sidecar.name, sidecar.read_bytes())
    save_manifest(destination, manifest)
    save_progress(destination, accepted)
    return len(accepted)


def utc_now() -> str:
    """Return the current UTC time as an ISO 8601 string."""
    return datetime.now(UTC).isoformat()
