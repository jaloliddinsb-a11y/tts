"""Session manifests, take naming, metadata sidecars, and resumable progress.

A session lives in one directory holding ``session.json`` (the manifest),
``progress.json`` (accepted takes), and one WAV plus one JSON sidecar per
take. Takes are written as 48 kHz / 24-bit / mono PCM via ``soundfile``;
``soundfile`` is imported lazily so importing this module never requires
the native library.
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from multivoice_recorder.errors import SessionError

SAMPLE_RATE = 48000
BIT_DEPTH = 24
CHANNELS = 1


@dataclass(frozen=True)
class SessionManifest:
    """Identity and format of one recording session.

    Attributes:
        speaker_id: Short speaker label used in take filenames.
        session_id: Short session label used in take filenames.
        mic: Microphone model.
        interface: Audio interface model.
        room: Recording room description.
        date: Session date (ISO 8601).
        prompt_set_version: Version tag of the prompt set being recorded.
        sample_rate: Capture sample rate in Hz.
        bit_depth: Capture bit depth.
        channels: Capture channel count.
    """

    speaker_id: str
    session_id: str
    mic: str
    interface: str
    room: str
    date: str
    prompt_set_version: str
    sample_rate: int = SAMPLE_RATE
    bit_depth: int = BIT_DEPTH
    channels: int = CHANNELS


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
        SessionError: If the take number is not positive.
    """
    if take < 1:
        raise SessionError(f"take number must be positive, got {take}")
    return f"{speaker_id}_{session_id}_{prompt_id}_take{take:02d}.wav"


def manifest_path(directory: Path) -> Path:
    """Return the manifest file path inside a session directory."""
    return directory / "session.json"


def progress_path(directory: Path) -> Path:
    """Return the progress file path inside a session directory."""
    return directory / "progress.json"


def save_manifest(directory: Path, manifest: SessionManifest) -> None:
    """Write the session manifest, creating the directory if needed."""
    directory.mkdir(parents=True, exist_ok=True)
    text = json.dumps(asdict(manifest), ensure_ascii=False, indent=2)
    manifest_path(directory).write_text(text + "\n", encoding="utf-8")


def load_manifest(directory: Path) -> SessionManifest:
    """Read and validate the session manifest.

    Args:
        directory: Session directory containing ``session.json``.

    Returns:
        The parsed manifest.

    Raises:
        SessionError: If the file is missing or malformed.
    """
    path = manifest_path(directory)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return SessionManifest(**data)
    except (OSError, ValueError, TypeError) as exc:
        raise SessionError(f"cannot load session manifest {path}: {exc}") from exc


def load_progress(directory: Path) -> dict[str, str]:
    """Return accepted takes as a prompt-id to filename mapping.

    Args:
        directory: Session directory; a missing progress file means an
            empty (fresh) session.

    Returns:
        Mapping of accepted prompt ids to their take filenames.

    Raises:
        SessionError: If the progress file is malformed.
    """
    path = progress_path(directory)
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SessionError(f"cannot load progress {path}: {exc}") from exc
    accepted = data.get("accepted", {})
    if not isinstance(accepted, dict):
        raise SessionError(f"progress {path}: 'accepted' must be an object")
    return {str(key): str(value) for key, value in accepted.items()}


def save_progress(directory: Path, accepted: dict[str, str]) -> None:
    """Persist accepted takes for resume."""
    directory.mkdir(parents=True, exist_ok=True)
    text = json.dumps({"accepted": accepted}, ensure_ascii=False, indent=2)
    progress_path(directory).write_text(text + "\n", encoding="utf-8")


def next_take_number(directory: Path, speaker_id: str, session_id: str, prompt_id: str) -> int:
    """Return the next free take number for a prompt.

    Args:
        directory: Session directory holding existing takes.
        speaker_id: Speaker label.
        session_id: Session label.
        prompt_id: Prompt id.

    Returns:
        One past the highest existing take number, or 1 when none exist.
    """
    prefix = f"{speaker_id}_{session_id}_{prompt_id}_take"
    highest = 0
    for path in directory.glob(f"{prefix}*.wav"):
        suffix = path.stem[len(prefix) :]
        if suffix.isdigit():
            highest = max(highest, int(suffix))
    return highest + 1


def sidecar_path(wav_path: Path) -> Path:
    """Return the JSON sidecar path for a take WAV."""
    return wav_path.with_suffix(".json")


def write_sidecar(path: Path, metadata: dict[str, object]) -> None:
    """Write a take metadata sidecar as JSON."""
    path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_wav(path: Path, samples: NDArray[np.float64], sample_rate: int) -> None:
    """Write a 24-bit PCM WAV via soundfile (imported lazily).

    Args:
        path: Destination WAV path.
        samples: Mono samples in [-1, 1].
        sample_rate: Sample rate in Hz.
    """
    import soundfile as sf

    sf.write(path, samples, sample_rate, subtype="PCM_24")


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
