"""Utterance manifests: typed records, JSONL I/O, speaker-disjoint splits.

A manifest is a JSONL file with one utterance per line. Audio paths are
relative to the manifest file's parent directory, so a manifest and its
audio can be moved together. Splits are assigned by hashing the speaker
ID, which makes them deterministic and speaker-disjoint by construction:
every utterance of a speaker lands in the same split.
"""

import hashlib
import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Self, cast

from multivoice_data.errors import ManifestError

SPLITS = ("train", "dev", "test")


@dataclass(frozen=True)
class QualityMetrics:
    """Measured quality signals for one utterance.

    Attributes:
        clipping_ratio: Fraction of samples at or beyond +/-0.999 full scale.
        snr_db: Estimated signal-to-noise ratio in dB (frame-power percentiles).
        loudness_lufs: Approximate integrated loudness; None for digital silence.
        silence_ratio: Fraction of samples below -50 dBFS.
        speech_rate: Non-whitespace characters of normalized text per second.
    """

    clipping_ratio: float
    snr_db: float
    loudness_lufs: float | None
    silence_ratio: float
    speech_rate: float


@dataclass(frozen=True)
class Utterance:
    """One training utterance: audio, text, provenance, quality, split.

    Attributes:
        id: Unique key within the manifest (also the shard sample key).
        audio_path: Audio file path relative to the manifest's directory.
        text: Raw transcript; empty when the segment is not transcribed yet.
        normalized_text: Spoken-form text from the text frontend (empty until set).
        speaker_id: Speaker label; splits are disjoint over this field.
        language: BCP 47 language tag.
        duration_s: Audio duration in seconds.
        sample_rate: Audio sample rate in Hz.
        source: Dataset or recording source name.
        license: License of the audio (not only the labels).
        quality: Measured quality metrics, once evaluated.
        split: One of train/dev/test, once assigned.
        noise_floor_db: Noise floor (dB, frame power) measured on the
            original recording the utterance was cut from; the quality
            filter uses it for SNR so cutting does not distort the estimate.
    """

    id: str
    audio_path: str
    text: str
    normalized_text: str
    speaker_id: str
    language: str
    duration_s: float
    sample_rate: int
    source: str
    license: str
    quality: QualityMetrics | None = None
    split: str | None = None
    noise_floor_db: float | None = None

    def __post_init__(self) -> None:
        """Validate required fields at construction."""
        for name in ("id", "audio_path", "speaker_id", "language", "source", "license"):
            if not getattr(self, name):
                raise ManifestError(f"utterance field {name!r} must not be empty")
        if self.duration_s < 0 or math.isnan(self.duration_s):
            raise ManifestError(f"utterance {self.id!r}: duration_s must be >= 0")
        if self.sample_rate <= 0:
            raise ManifestError(f"utterance {self.id!r}: sample_rate must be positive")
        if self.split is not None and self.split not in SPLITS:
            raise ManifestError(f"utterance {self.id!r}: invalid split {self.split!r}")

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable dict of all fields."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> Self:
        """Build an utterance from a parsed JSON object, validating the schema.

        Args:
            data: Parsed JSON object with exactly the utterance fields.

        Returns:
            The validated utterance.

        Raises:
            ManifestError: If keys are missing or unknown, or values are invalid.
        """
        expected = {
            "id",
            "audio_path",
            "text",
            "normalized_text",
            "speaker_id",
            "language",
            "duration_s",
            "sample_rate",
            "source",
            "license",
            "quality",
            "split",
        }
        missing = expected - data.keys()
        unknown = data.keys() - expected - {"noise_floor_db"}
        if missing or unknown:
            raise ManifestError(
                f"manifest schema mismatch: missing={sorted(missing)} unknown={sorted(unknown)}"
            )
        string_fields = (
            "id",
            "audio_path",
            "text",
            "normalized_text",
            "speaker_id",
            "language",
            "source",
            "license",
        )
        for name in string_fields:
            if not isinstance(data[name], str):
                raise ManifestError(f"field {name!r} must be a string")
        if not isinstance(data["duration_s"], (int, float)) or isinstance(data["duration_s"], bool):
            raise ManifestError("field 'duration_s' must be a number")
        if not isinstance(data["sample_rate"], int) or isinstance(data["sample_rate"], bool):
            raise ManifestError("field 'sample_rate' must be an integer")
        if data["split"] is not None and not isinstance(data["split"], str):
            raise ManifestError("field 'split' must be a string or null")
        noise_floor = data.get("noise_floor_db")
        if noise_floor is not None and (
            not isinstance(noise_floor, (int, float)) or isinstance(noise_floor, bool)
        ):
            raise ManifestError("field 'noise_floor_db' must be a number or null")
        quality: QualityMetrics | None = None
        if data["quality"] is not None:
            if not isinstance(data["quality"], dict):
                raise ManifestError("field 'quality' must be an object or null")
            quality = _quality_from_dict(cast(dict[str, object], data["quality"]))
        return cls(
            id=cast(str, data["id"]),
            audio_path=cast(str, data["audio_path"]),
            text=cast(str, data["text"]),
            normalized_text=cast(str, data["normalized_text"]),
            speaker_id=cast(str, data["speaker_id"]),
            language=cast(str, data["language"]),
            duration_s=float(data["duration_s"]),
            sample_rate=data["sample_rate"],
            source=cast(str, data["source"]),
            license=cast(str, data["license"]),
            quality=quality,
            split=data["split"],
            noise_floor_db=None if noise_floor is None else float(noise_floor),
        )


def _quality_from_dict(data: dict[str, object]) -> QualityMetrics:
    """Parse the nested quality-metrics object."""
    expected = {"clipping_ratio", "snr_db", "loudness_lufs", "silence_ratio", "speech_rate"}
    if data.keys() != expected:
        raise ManifestError(f"quality schema mismatch: keys={sorted(data)}")
    for name in ("clipping_ratio", "snr_db", "silence_ratio", "speech_rate"):
        if not isinstance(data[name], (int, float)) or isinstance(data[name], bool):
            raise ManifestError(f"quality field {name!r} must be a number")
    loudness = data["loudness_lufs"]
    if loudness is not None and (
        not isinstance(loudness, (int, float)) or isinstance(loudness, bool)
    ):
        raise ManifestError("quality field 'loudness_lufs' must be a number or null")
    return QualityMetrics(
        clipping_ratio=float(cast(float, data["clipping_ratio"])),
        snr_db=float(cast(float, data["snr_db"])),
        loudness_lufs=None if loudness is None else float(loudness),
        silence_ratio=float(cast(float, data["silence_ratio"])),
        speech_rate=float(cast(float, data["speech_rate"])),
    )


@dataclass(frozen=True)
class Rejection:
    """An utterance dropped by the quality filter, with its reason codes.

    Attributes:
        id: Utterance id from the input manifest.
        audio_path: Audio path relative to the rejection file's directory.
        reasons: Stable reason codes (duration, clipping, snr, ...).
    """

    id: str
    audio_path: str
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable dict of all fields."""
        return {"id": self.id, "audio_path": self.audio_path, "reasons": list(self.reasons)}

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> Self:
        """Build a rejection from a parsed JSON object.

        Args:
            data: Parsed JSON object with id, audio_path, and reasons.

        Returns:
            The validated rejection.

        Raises:
            ManifestError: If the schema does not match.
        """
        if data.keys() != {"id", "audio_path", "reasons"}:
            raise ManifestError(f"rejection schema mismatch: keys={sorted(data)}")
        if not isinstance(data["id"], str) or not isinstance(data["audio_path"], str):
            raise ManifestError("rejection 'id' and 'audio_path' must be strings")
        reasons = data["reasons"]
        if not isinstance(reasons, list) or not all(isinstance(r, str) for r in reasons):
            raise ManifestError("rejection 'reasons' must be a list of strings")
        return cls(id=data["id"], audio_path=data["audio_path"], reasons=tuple(reasons))


def _write_jsonl(rows: list[dict[str, object]], path: Path) -> None:
    """Write deterministic JSONL (sorted keys, one object per line)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows]
    path.write_text("".join(lines), encoding="utf-8")


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    """Read JSONL, skipping blank lines, with line-numbered errors."""
    rows: list[dict[str, object]] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            data = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ManifestError(f"{path}:{number}: invalid JSON: {exc.msg}") from exc
        if not isinstance(data, dict):
            raise ManifestError(f"{path}:{number}: expected a JSON object")
        rows.append(cast(dict[str, object], data))
    return rows


def write_manifest(utterances: list[Utterance], path: Path) -> None:
    """Write utterances to a JSONL manifest.

    Args:
        utterances: Records to write, in the given order.
        path: Destination file; parent directories are created.

    Raises:
        ManifestError: If two utterances share an id.
    """
    _check_unique_ids([u.id for u in utterances], path)
    _write_jsonl([u.to_dict() for u in utterances], path)


def read_manifest(path: Path) -> list[Utterance]:
    """Read and validate a JSONL manifest.

    Args:
        path: Manifest file.

    Returns:
        The utterances in file order.

    Raises:
        ManifestError: On invalid JSON, schema violations, or duplicate ids.
    """
    rows = _read_jsonl(path)
    utterances = [Utterance.from_dict(row) for row in rows]
    _check_unique_ids([u.id for u in utterances], path)
    return utterances


def _check_unique_ids(ids: list[str], path: Path) -> None:
    """Raise when ids repeat."""
    seen: set[str] = set()
    for ident in ids:
        if ident in seen:
            raise ManifestError(f"{path}: duplicate utterance id {ident!r}")
        seen.add(ident)


def write_rejections(rejections: list[Rejection], path: Path) -> None:
    """Write filter rejections to a JSONL file.

    Args:
        rejections: Rejection records.
        path: Destination file; parent directories are created.
    """
    _write_jsonl([r.to_dict() for r in rejections], path)


def read_rejections(path: Path) -> list[Rejection]:
    """Read filter rejections from a JSONL file.

    Args:
        path: Rejection file.

    Returns:
        The rejections in file order.

    Raises:
        ManifestError: On invalid JSON or schema violations.
    """
    return [Rejection.from_dict(row) for row in _read_jsonl(path)]


def assign_split(speaker_id: str, train: float = 0.9, dev: float = 0.05) -> str:
    """Assign a split deterministically from the speaker ID hash.

    The first 64 bits of SHA-256(speaker_id) map to a uniform value in
    [0, 1); values below ``train`` go to train, below ``train + dev`` to
    dev, the rest to test. The same speaker always gets the same split.

    Args:
        speaker_id: Speaker label to hash.
        train: Train fraction (default 0.9).
        dev: Dev fraction (default 0.05); test gets the remainder.

    Returns:
        One of "train", "dev", "test".

    Raises:
        ManifestError: If the fractions are invalid.
    """
    if train <= 0 or dev < 0 or train + dev >= 1:
        raise ManifestError("split fractions must satisfy train > 0, dev >= 0, train + dev < 1")
    digest = hashlib.sha256(speaker_id.encode("utf-8")).digest()
    value = int.from_bytes(digest[:8], "big") / 2**64
    if value < train:
        return "train"
    if value < train + dev:
        return "dev"
    return "test"


def split_by_speaker(
    utterances: list[Utterance], train: float = 0.9, dev: float = 0.05
) -> list[Utterance]:
    """Return copies of the utterances with speaker-disjoint splits set.

    Args:
        utterances: Input records.
        train: Train fraction.
        dev: Dev fraction; test gets the remainder.

    Returns:
        New utterances with the split field assigned.

    Raises:
        ManifestError: If the fractions are invalid.
    """
    return [replace(u, split=assign_split(u.speaker_id, train, dev)) for u in utterances]
