"""WebDataset-compatible tar shards: writer, reader, checksum index.

WebDataset shards are plain POSIX tar archives whose members are named
``{key}.{extension}`` and grouped by key. The standard library's
``tarfile`` covers writing and reading fully, so this module implements
the format directly instead of adding the ``webdataset`` dependency
(BSD-3-Clause, but unnecessary for our write/read needs); the runtime
stays numpy + soundfile + the workspace packages.

Members per sample: ``{key}.flac`` (or ``.wav``), ``{key}.json``
metadata, and optional ``{key}.phonemes.txt``. Keys must not contain
dots or path separators (WebDataset splits at the first dot). Writing
is deterministic: samples are sorted by key, member order is fixed,
and tar headers carry mtime 0, so identical inputs produce identical
shard bytes. ``index.json`` records per-shard sha256 checksums, sample
counts, byte totals, and the manifest hash for idempotent re-runs.
"""

import hashlib
import io
import json
import tarfile
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Self, cast

import numpy as np
import soundfile as sf
from numpy.typing import NDArray

from multivoice_data.errors import DataError, ShardError

_AUDIO_FORMATS = {"flac": "FLAC", "wav": "WAV"}
_TAR_OVERHEAD_PER_FILE = 1024


@dataclass(frozen=True)
class ShardSample:
    """One sample to write into a shard.

    Attributes:
        key: Sample key; no dots or path separators.
        audio: Mono float samples.
        sample_rate: Sample rate in Hz.
        metadata: JSON-serializable metadata (written as {key}.json).
        phonemes: Optional space-separated phonemes ({key}.phonemes.txt).
    """

    key: str
    audio: NDArray[np.float64]
    sample_rate: int
    metadata: dict[str, object]
    phonemes: str | None = None


@dataclass(frozen=True)
class ShardInfo:
    """Index entry for one shard file.

    Attributes:
        name: Shard file name relative to the shard directory.
        sha256: Hex checksum of the shard file.
        num_samples: Samples in the shard.
        size_bytes: Shard file size in bytes.
    """

    name: str
    sha256: str
    num_samples: int
    size_bytes: int


@dataclass(frozen=True)
class ShardIndex:
    """The shard index written to index.json.

    Attributes:
        shards: Per-shard entries in write order.
        num_samples: Total samples across shards.
        total_bytes: Total shard bytes.
        manifest_sha256: Checksum of the source manifest, when known.
    """

    shards: tuple[ShardInfo, ...]
    num_samples: int
    total_bytes: int
    manifest_sha256: str | None = None

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable dict."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> Self:
        """Build an index from a parsed JSON object.

        Args:
            data: Parsed index.json content.

        Returns:
            The validated index.

        Raises:
            ShardError: If the schema does not match.
        """
        required = {"shards", "num_samples", "total_bytes", "manifest_sha256"}
        if data.keys() != required:
            raise ShardError(f"index schema mismatch: keys={sorted(data)}")
        shards_raw = data["shards"]
        if not isinstance(shards_raw, list):
            raise ShardError("index 'shards' must be a list")
        shards: list[ShardInfo] = []
        for entry in shards_raw:
            if not isinstance(entry, dict):
                raise ShardError("index shard entries must be objects")
            info = cast(dict[str, object], entry)
            if info.keys() != {"name", "sha256", "num_samples", "size_bytes"}:
                raise ShardError(f"index shard schema mismatch: keys={sorted(info)}")
            if not isinstance(info["name"], str) or not isinstance(info["sha256"], str):
                raise ShardError("index shard 'name' and 'sha256' must be strings")
            if not isinstance(info["num_samples"], int) or not isinstance(info["size_bytes"], int):
                raise ShardError("index shard counts must be integers")
            shards.append(
                ShardInfo(
                    name=info["name"],
                    sha256=info["sha256"],
                    num_samples=info["num_samples"],
                    size_bytes=info["size_bytes"],
                )
            )
        if not isinstance(data["num_samples"], int) or not isinstance(data["total_bytes"], int):
            raise ShardError("index totals must be integers")
        manifest = data["manifest_sha256"]
        if manifest is not None and not isinstance(manifest, str):
            raise ShardError("index 'manifest_sha256' must be a string or null")
        return cls(
            shards=tuple(shards),
            num_samples=data["num_samples"],
            total_bytes=data["total_bytes"],
            manifest_sha256=manifest,
        )


def _validate_key(key: str) -> None:
    """Reject keys that break WebDataset naming."""
    if not key or "." in key or "/" in key or "\\" in key:
        raise ShardError(f"invalid shard key {key!r}: no dots or path separators allowed")


def _encode_audio(audio: NDArray[np.float64], sample_rate: int, audio_format: str) -> bytes:
    """Encode mono audio as 16-bit FLAC or WAV bytes."""
    buf = io.BytesIO()
    sf.write(buf, audio, sample_rate, format=_AUDIO_FORMATS[audio_format], subtype="PCM_16")
    return buf.getvalue()


def _sha256_file(path: Path) -> str:
    """Stream a file's sha256 checksum."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_shards(
    samples: list[ShardSample],
    out_dir: Path,
    prefix: str = "shard",
    max_shard_mb: float | None = 256.0,
    max_shard_count: int | None = None,
    audio_format: str = "flac",
    manifest_sha256: str | None = None,
) -> ShardIndex:
    """Write samples to deterministic WebDataset tar shards plus index.json.

    Samples are sorted by key. A new shard starts when the current one
    reached ``max_shard_count`` samples or adding the next sample would
    exceed ``max_shard_mb`` (estimated from encoded member sizes).

    Args:
        samples: Samples to write.
        out_dir: Destination directory; created when missing.
        prefix: Shard file name prefix (default "shard").
        max_shard_mb: Target shard size in MB (default 256).
        max_shard_count: Target samples per shard; None disables the count cap.
        audio_format: "flac" (default) or "wav".
        manifest_sha256: Source manifest checksum to record in the index.

    Returns:
        The shard index (also written to out_dir/index.json).

    Raises:
        DataError: If the format or size caps are invalid.
        ShardError: If keys are invalid or duplicate.
    """
    if audio_format not in _AUDIO_FORMATS:
        raise DataError(f"audio_format must be one of {sorted(_AUDIO_FORMATS)}")
    if max_shard_mb is None and max_shard_count is None:
        raise DataError("at least one of max_shard_mb, max_shard_count must be set")
    if max_shard_mb is not None and max_shard_mb <= 0:
        raise DataError("max_shard_mb must be positive")
    if max_shard_count is not None and max_shard_count <= 0:
        raise DataError("max_shard_count must be positive")
    ordered = sorted(samples, key=lambda s: s.key)
    seen: set[str] = set()
    for sample in ordered:
        _validate_key(sample.key)
        if sample.key in seen:
            raise ShardError(f"duplicate shard key {sample.key!r}")
        seen.add(sample.key)
    out_dir.mkdir(parents=True, exist_ok=True)
    max_bytes = int(max_shard_mb * 1024 * 1024) if max_shard_mb is not None else None
    infos: list[ShardInfo] = []
    current: list[tuple[str, bytes]] = []
    current_samples = 0
    current_bytes = 0

    def flush() -> None:
        """Write the buffered members as one tar shard."""
        nonlocal current, current_samples, current_bytes
        if not current:
            return
        name = f"{prefix}-{len(infos):05d}.tar"
        path = out_dir / name
        with tarfile.open(path, "w", format=tarfile.USTAR_FORMAT) as tar:
            for member_name, data in current:
                info = tarfile.TarInfo(member_name)
                info.size = len(data)
                info.mtime = 0
                info.uid = 0
                info.gid = 0
                info.uname = ""
                info.gname = ""
                tar.addfile(info, io.BytesIO(data))
        infos.append(
            ShardInfo(
                name=name,
                sha256=_sha256_file(path),
                num_samples=current_samples,
                size_bytes=path.stat().st_size,
            )
        )
        current = []
        current_samples = 0
        current_bytes = 0

    for sample in ordered:
        audio_bytes = _encode_audio(sample.audio, sample.sample_rate, audio_format)
        metadata_json = json.dumps(sample.metadata, ensure_ascii=False, sort_keys=True)
        metadata_bytes = metadata_json.encode("utf-8")
        members = [
            (f"{sample.key}.{audio_format}", audio_bytes),
            (f"{sample.key}.json", metadata_bytes),
        ]
        if sample.phonemes is not None:
            members.append((f"{sample.key}.phonemes.txt", sample.phonemes.encode("utf-8")))
        sample_bytes = sum(len(data) + _TAR_OVERHEAD_PER_FILE for _, data in members)
        count_full = max_shard_count is not None and current_samples >= max_shard_count
        size_full = max_bytes is not None and current_bytes + sample_bytes > max_bytes
        if current and (count_full or size_full):
            flush()
        current.extend(members)
        current_samples += 1
        current_bytes += sample_bytes
    flush()
    index = ShardIndex(
        shards=tuple(infos),
        num_samples=sum(i.num_samples for i in infos),
        total_bytes=sum(i.size_bytes for i in infos),
        manifest_sha256=manifest_sha256,
    )
    (out_dir / "index.json").write_text(
        json.dumps(index.to_dict(), ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    return index


def read_index(path: Path) -> ShardIndex:
    """Read and validate an index.json file.

    Args:
        path: Index file path.

    Returns:
        The shard index.

    Raises:
        ShardError: On invalid JSON or schema violations.
    """
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ShardError(f"{path}: invalid JSON: {exc.msg}") from exc
    if not isinstance(data, dict):
        raise ShardError(f"{path}: index must be a JSON object")
    return ShardIndex.from_dict(cast(dict[str, object], data))


def verify_shards(index_path: Path) -> None:
    """Verify every shard against its recorded checksum and size.

    Args:
        index_path: Path to index.json; shards resolve relative to it.

    Raises:
        ShardError: If a shard is missing or its checksum/size differs.
    """
    index = read_index(index_path)
    for info in index.shards:
        path = index_path.parent / info.name
        if not path.is_file():
            raise ShardError(f"missing shard {path}")
        if path.stat().st_size != info.size_bytes:
            raise ShardError(f"shard {info.name}: size mismatch")
        if _sha256_file(path) != info.sha256:
            raise ShardError(f"shard {info.name}: sha256 mismatch")


def read_shard(path: Path) -> Iterator[ShardSample]:
    """Iterate samples back from one tar shard.

    Members are grouped by key in archive order (the writer keeps each
    sample's members contiguous). Audio is decoded to float64 mono.

    Args:
        path: Shard tar file.

    Yields:
        Samples in archive order.

    Raises:
        ShardError: On unknown member extensions or incomplete samples.
    """
    groups: dict[str, dict[str, bytes]] = {}
    order: list[str] = []
    with tarfile.open(path, "r") as tar:
        for member in tar.getmembers():
            if not member.isfile():
                continue
            key, _, suffix = member.name.partition(".")
            if suffix not in {"flac", "wav", "json", "phonemes.txt"}:
                raise ShardError(f"{path}: unexpected member {member.name!r}")
            handle = tar.extractfile(member)
            if handle is None:
                raise ShardError(f"{path}: cannot read member {member.name!r}")
            data = handle.read()
            if key not in groups:
                groups[key] = {}
                order.append(key)
            groups[key][suffix] = data
    for key in order:
        parts = groups[key]
        audio_suffix = "flac" if "flac" in parts else "wav" if "wav" in parts else None
        if audio_suffix is None or "json" not in parts:
            raise ShardError(f"{path}: sample {key!r} is missing audio or metadata")
        audio, sample_rate = sf.read(io.BytesIO(parts[audio_suffix]), dtype="float64")
        metadata = json.loads(parts["json"].decode("utf-8"))
        if not isinstance(metadata, dict):
            raise ShardError(f"{path}: metadata of {key!r} must be a JSON object")
        phonemes = parts["phonemes.txt"].decode("utf-8") if "phonemes.txt" in parts else None
        yield ShardSample(
            key=key,
            audio=np.asarray(audio, dtype=np.float64),
            sample_rate=int(sample_rate),
            metadata=cast(dict[str, object], metadata),
            phonemes=phonemes,
        )
