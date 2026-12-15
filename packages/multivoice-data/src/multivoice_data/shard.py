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
is deterministic: samples arrive sorted by key, member order is fixed,
and tar headers carry mtime 0, so identical inputs produce identical
shard bytes. Samples are encoded one at a time and the finished set is
published as a complete replacement (obsolete managed shards removed,
unmanaged files untouched). ``index.json`` records per-shard sha256
checksums, sample counts, byte totals, the manifest hash, and a
content-and-settings fingerprint for idempotent re-runs.
"""

import hashlib
import io
import json
import logging
import os
import re
import shutil
import tarfile
import tempfile
from collections.abc import Collection, Iterable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Self, cast

import numpy as np
import soundfile as sf
from numpy.typing import NDArray

from multivoice_data.errors import DataError, ShardError

_LOG = logging.getLogger(__name__)
_AUDIO_FORMATS = {"flac": "FLAC", "wav": "WAV"}
_TAR_OVERHEAD_PER_FILE = 1024
_MANAGED_SHARD = re.compile(r"[^/\\]+-\d{5,}\.tar")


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
        fingerprint: Checksum of the manifest, every sample's audio content,
            and the shard settings; used to detect when a rebuild is needed.
    """

    shards: tuple[ShardInfo, ...]
    num_samples: int
    total_bytes: int
    manifest_sha256: str | None = None
    fingerprint: str | None = None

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
        required = {"shards", "num_samples", "total_bytes", "manifest_sha256", "fingerprint"}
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
        for info_ in shards:
            bad = info_.name in ("", ".", "..") or Path(info_.name).name != info_.name
            if bad or "\\" in info_.name or not info_.name.endswith(".tar"):
                raise ShardError(f"index shard name {info_.name!r} is not a plain .tar basename")
        names = [info.name for info in shards]
        if len(names) != len(set(names)):
            raise ShardError("index contains duplicate shard names")
        if not isinstance(data["num_samples"], int) or not isinstance(data["total_bytes"], int):
            raise ShardError("index totals must be integers")
        if data["num_samples"] != sum(info.num_samples for info in shards):
            raise ShardError("index num_samples does not match its shard entries")
        if data["total_bytes"] != sum(info.size_bytes for info in shards):
            raise ShardError("index total_bytes does not match its shard entries")
        manifest = data["manifest_sha256"]
        if manifest is not None and not isinstance(manifest, str):
            raise ShardError("index 'manifest_sha256' must be a string or null")
        fingerprint = data["fingerprint"]
        if fingerprint is not None and not isinstance(fingerprint, str):
            raise ShardError("index 'fingerprint' must be a string or null")
        return cls(
            shards=tuple(shards),
            num_samples=data["num_samples"],
            total_bytes=data["total_bytes"],
            manifest_sha256=manifest,
            fingerprint=fingerprint,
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


def _shard_info(path: Path, num_samples: int) -> ShardInfo:
    """Build an index entry for a finished shard file."""
    return ShardInfo(
        name=path.name,
        sha256=_sha256_file(path),
        num_samples=num_samples,
        size_bytes=path.stat().st_size,
    )


def _is_managed_name(name: str, prefix: str) -> bool:
    """Return True for ``<prefix>-NNNNN.tar`` basenames without path parts."""
    if not name.startswith(f"{prefix}-") or not name.endswith(".tar"):
        return False
    number = name[len(prefix) + 1 : -len(".tar")]
    return number.isdigit() and len(number) >= 5 and Path(name).name == name


def _matches_record(path: Path, info: ShardInfo) -> bool:
    """Return True when a file has the size and sha256 an index recorded."""
    return path.stat().st_size == info.size_bytes and _sha256_file(path) == info.sha256


def reconcile_shards(
    out_dir: Path,
    index: ShardIndex,
    prefix: str = "shard",
    previous: ShardIndex | None = None,
) -> list[str]:
    """Remove managed shard archives that the index does not reference.

    The inventory of removable files is the directory listing filtered by
    name: ``<prefix>-NNNNN.tar`` for the current prefix, plus the shards the
    ``previous`` index recorded, so rebuilding under a different prefix
    still retires the old archives. A name from ``previous`` is removed only
    if it is a plain ``<name>-NNNNN.tar`` basename, a regular (non-symlink)
    file whose resolved parent is ``out_dir``, and its size and sha256 equal
    the previous index entry (so a stale or forged index cannot name a
    foreign file); a mismatch is kept and logged. Everything else is left
    alone. Safe to call on every run,
    which also repairs an interrupted publication.

    This function deletes files, so the caller must have established that
    ``index`` is complete (see :func:`verify_index_complete`); it never
    deletes on the strength of an index it cannot rely on.

    Args:
        out_dir: Shard directory.
        index: The current (committed) index.
        prefix: Managed shard file name prefix of the current build.
        previous: The index this one replaces, when known.

    Returns:
        Names of the removed files, sorted.
    """
    if not out_dir.is_dir():
        return []
    keep = {info.name for info in index.shards}
    retired = {info.name: info for info in previous.shards} if previous is not None else {}
    root = out_dir.resolve()
    removed: list[str] = []
    for path in sorted(out_dir.iterdir()):
        name = path.name
        if name in keep:
            continue
        recorded = retired.get(name)
        if not _is_managed_name(name, prefix) and (
            recorded is None or _MANAGED_SHARD.fullmatch(name) is None
        ):
            continue
        if path.is_symlink() or not path.is_file() or path.resolve().parent != root:
            continue
        if (
            recorded is not None
            and not _is_managed_name(name, prefix)
            and not _matches_record(path, recorded)
        ):
            _LOG.warning("keeping %s: it does not match the previous index entry", name)
            continue
        path.unlink()
        removed.append(name)
    return removed


def verify_index_complete(index_path: Path, expected_keys: Collection[str]) -> None:
    """Check that an index covers exactly the expected samples.

    Compares the sample keys stored in the shard archives (member headers
    only; no audio is decoded) with ``expected_keys``, and each shard's
    actual sample count with its index entry. An index that lost a shard
    entry, or that lists archives with missing, extra or duplicate samples,
    is rejected so the caller rebuilds instead of trusting it.

    Args:
        index_path: Path to index.json; shards resolve relative to it.
        expected_keys: Keys of every sample the index must contain.

    Raises:
        ShardError: If the shards do not hold exactly the expected samples.
    """
    index = read_index(index_path)
    expected = set(expected_keys)
    if index.num_samples != len(expected):
        raise ShardError(f"index lists {index.num_samples} samples, expected {len(expected)}")
    found: set[str] = set()
    for info in index.shards:
        try:
            with tarfile.open(index_path.parent / info.name, "r") as tar:
                keys = [member.name.partition(".")[0] for member in tar if member.isfile()]
        except (OSError, tarfile.TarError) as exc:
            raise ShardError(f"cannot list shard {info.name}: {exc}") from exc
        unique = set(keys)
        if len(unique) != info.num_samples:
            raise ShardError(
                f"shard {info.name} holds {len(unique)} samples, index says {info.num_samples}"
            )
        if unique & found:
            raise ShardError(f"shard {info.name} repeats samples of another shard")
        found |= unique
    if found != expected:
        raise ShardError(
            f"shards hold {len(found - expected)} unexpected and lack {len(expected - found)} "
            "expected samples"
        )


def _publish_shards(
    tmp_dir: Path,
    out_dir: Path,
    index: ShardIndex,
    prefix: str,
    previous: ShardIndex | None,
) -> None:
    """Move a freshly written shard set into place, then drop obsolete files.

    New shard files are moved first and ``index.json`` last, so the index
    is the commit point of the replacement; obsolete archives are then
    removed by :func:`reconcile_shards`, which later runs repeat if this
    one is interrupted. The new index is complete by construction.
    """
    for info in index.shards:
        os.replace(tmp_dir / info.name, out_dir / info.name)
    os.replace(tmp_dir / "index.json", out_dir / "index.json")
    reconcile_shards(out_dir, index, prefix, previous)


def _read_previous_index(out_dir: Path) -> ShardIndex | None:
    """Read the index being replaced; None when absent or unusable."""
    path = out_dir / "index.json"
    if not path.is_file():
        return None
    try:
        return read_index(path)
    except (ShardError, OSError, UnicodeDecodeError):
        return None


def write_shards(
    samples: Iterable[ShardSample],
    out_dir: Path,
    prefix: str = "shard",
    max_shard_mb: float | None = 256.0,
    max_shard_count: int | None = None,
    audio_format: str = "flac",
    manifest_sha256: str | None = None,
    fingerprint: str | None = None,
) -> ShardIndex:
    """Write samples to deterministic WebDataset tar shards plus index.json.

    Samples must already be sorted by unique key; they are consumed as an
    iterable and encoded one at a time, so memory stays bounded by a single
    sample regardless of the dataset size. A new shard starts when the
    current one reached ``max_shard_count`` samples or adding the next
    sample would exceed ``max_shard_mb`` (estimated from encoded member
    sizes).

    The whole set is written to a temporary directory and then published
    into ``out_dir`` as a complete replacement: obsolete shard files from
    the previous index (whatever its prefix) and of the current prefix are
    removed, while files the pipeline did not create are left in place.

    Args:
        samples: Samples to write, sorted by unique key.
        out_dir: Destination directory; created when missing.
        prefix: Shard file name prefix (default "shard").
        max_shard_mb: Target shard size in MB (default 256).
        max_shard_count: Target samples per shard; None disables the count cap.
        audio_format: "flac" (default) or "wav".
        manifest_sha256: Source manifest checksum to record in the index.
        fingerprint: Content-and-settings fingerprint to record in the index.

    Returns:
        The shard index (also written to out_dir/index.json).

    Raises:
        DataError: If the format or size caps are invalid.
        ShardError: If keys are invalid, duplicate, or out of order.
    """
    if audio_format not in _AUDIO_FORMATS:
        raise DataError(f"audio_format must be one of {sorted(_AUDIO_FORMATS)}")
    if max_shard_mb is None and max_shard_count is None:
        raise DataError("at least one of max_shard_mb, max_shard_count must be set")
    if max_shard_mb is not None and max_shard_mb <= 0:
        raise DataError("max_shard_mb must be positive")
    if max_shard_count is not None and max_shard_count <= 0:
        raise DataError("max_shard_count must be positive")
    out_dir.mkdir(parents=True, exist_ok=True)
    max_bytes = int(max_shard_mb * 1024 * 1024) if max_shard_mb is not None else None
    tmp_dir = Path(tempfile.mkdtemp(prefix=f".{out_dir.name}-", dir=out_dir.parent))
    tar: tarfile.TarFile | None = None
    try:
        infos: list[ShardInfo] = []
        tar_path: Path | None = None
        current_samples = 0
        current_bytes = 0
        prev_key: str | None = None
        for sample in samples:
            _validate_key(sample.key)
            if prev_key is not None and sample.key <= prev_key:
                raise ShardError("samples must be sorted by unique key")
            prev_key = sample.key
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
            if tar is not None and (count_full or size_full):
                assert tar_path is not None
                tar.close()
                infos.append(_shard_info(tar_path, current_samples))
                tar = None
                tar_path = None
            if tar is None:
                name = f"{prefix}-{len(infos):05d}.tar"
                tar_path = tmp_dir / name
                tar = tarfile.open(tar_path, "w", format=tarfile.USTAR_FORMAT)  # noqa: SIM115
                current_samples = 0
                current_bytes = 0
            assert tar is not None
            for member_name, data in members:
                info = tarfile.TarInfo(member_name)
                info.size = len(data)
                info.mtime = 0
                info.uid = 0
                info.gid = 0
                info.uname = ""
                info.gname = ""
                tar.addfile(info, io.BytesIO(data))
            current_samples += 1
            current_bytes += sample_bytes
        if tar is not None:
            assert tar_path is not None
            tar.close()
            infos.append(_shard_info(tar_path, current_samples))
        index = ShardIndex(
            shards=tuple(infos),
            num_samples=sum(i.num_samples for i in infos),
            total_bytes=sum(i.size_bytes for i in infos),
            manifest_sha256=manifest_sha256,
            fingerprint=fingerprint,
        )
        (tmp_dir / "index.json").write_text(
            json.dumps(index.to_dict(), ensure_ascii=False, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
        _publish_shards(tmp_dir, out_dir, index, prefix, _read_previous_index(out_dir))
        return index
    finally:
        if tar is not None:
            tar.close()
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)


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
        ShardError: On unknown member extensions, duplicate or ambiguous
            members, incomplete samples, or audio/metadata decode errors.
    """
    groups: dict[str, dict[str, bytes]] = {}
    order: list[str] = []
    seen: set[str] = set()
    with tarfile.open(path, "r") as tar:
        for member in tar.getmembers():
            if not member.isfile():
                continue
            if member.name in seen:
                raise ShardError(f"{path}: duplicate member {member.name!r}")
            seen.add(member.name)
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
        if "flac" in parts and "wav" in parts:
            raise ShardError(f"{path}: sample {key!r} has both flac and wav audio")
        audio_suffix = "flac" if "flac" in parts else "wav" if "wav" in parts else None
        if audio_suffix is None or "json" not in parts:
            raise ShardError(f"{path}: sample {key!r} is missing audio or metadata")
        try:
            audio, sample_rate = sf.read(io.BytesIO(parts[audio_suffix]), dtype="float64")
        except (RuntimeError, ValueError) as exc:
            raise ShardError(f"{path}: cannot decode audio of {key!r}: {exc}") from exc
        try:
            metadata = json.loads(parts["json"].decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ShardError(f"{path}: invalid metadata of {key!r}: {exc}") from exc
        if not isinstance(metadata, dict):
            raise ShardError(f"{path}: metadata of {key!r} must be a JSON object")
        try:
            phonemes = parts["phonemes.txt"].decode("utf-8") if "phonemes.txt" in parts else None
        except UnicodeDecodeError as exc:
            raise ShardError(f"{path}: invalid phonemes of {key!r}: {exc}") from exc
        yield ShardSample(
            key=key,
            audio=np.asarray(audio, dtype=np.float64),
            sample_rate=int(sample_rate),
            metadata=cast(dict[str, object], metadata),
            phonemes=phonemes,
        )
