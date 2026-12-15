"""Shard discovery and safe extraction for the flow training reader.

The ``multivoice-data`` pipeline publishes WebDataset tar shards plus an
``index.json`` that is its commit point: the index lists exactly the
archives that belong to the dataset, with their size and sha256. This
module resolves shard sources against that contract and extracts members
defensively:

* **Indexed sources** (a directory or path containing ``index.json``)
  read exclusively the archives the index lists, in index order, after
  the producer's own validation (``read_index``/``verify_shards``: plain
  ``.tar`` basenames, no duplicates, files present, size and sha256
  match). A malformed or mismatching index is an error; there is never a
  fallback to globbing, so stale or unrelated archives next to the index
  are ignored.
* **Legacy sources** (no index) are only accepted with an explicit
  ``allow_unindexed=True`` and log a warning; they exist for simple test
  shards written without the pipeline.

Member rules (shared with the producer): members are flat
``{key}.{suffix}`` regular files with suffix ``flac``, ``wav``, ``json``
or ``phonemes.txt`` and keys without dots or path separators. Duplicate
members, samples with both audio formats, links, nested or hidden names,
and oversize members are rejected. Audio is extracted under sequential
file names inside a per-archive cache directory keyed by the archive's
sha256, written with ``O_EXCL | O_NOFOLLOW`` so pre-existing symlinks in
the cache are never followed.
"""

import hashlib
import json
import logging
import os
import re
import shutil
import tarfile
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from multivoice_data.errors import ShardError
from multivoice_data.shard import read_index, verify_shards
from multivoice_models.errors import DataError

logger = logging.getLogger(__name__)

INDEX_NAME = "index.json"
MAX_AUDIO_BYTES = 128 * 1024 * 1024
MAX_TEXT_BYTES = 1024 * 1024
_AUDIO_SUFFIXES = ("flac", "wav")
_TEXT_SUFFIXES = ("json", "phonemes.txt")
_ALL_SUFFIXES = (*_AUDIO_SUFFIXES, *_TEXT_SUFFIXES)
_NO_FOLLOW = getattr(os, "O_NOFOLLOW", 0)


@dataclass(frozen=True)
class ShardRef:
    """One archive to read.

    Attributes:
        path: Tar archive path.
        tag: Cache directory name for the extraction (stem plus checksum).
        num_samples: Sample count the index promises; None for legacy shards.
        sha256: Checksum of the archive (verified against the index, or
            computed for legacy shards); None only for hand-built refs.
    """

    path: Path
    tag: str
    num_samples: int | None
    sha256: str | None = None


@dataclass(frozen=True)
class ResolvedShards:
    """The archives of one shard source.

    Attributes:
        shards: Archives in reading order (index order when indexed).
        fingerprint: Dataset fingerprint from ``index.json``; None for legacy
            sources. When the index carries no fingerprint, the sha256 values
            of its archives stand in for it.
        indexed: True when the archives came from ``index.json``.
    """

    shards: tuple[ShardRef, ...]
    fingerprint: str | None
    indexed: bool


@dataclass(frozen=True)
class ExtractedSample:
    """One validated sample extracted from an archive.

    Attributes:
        key: Producer sample key.
        audio_path: Extracted audio file in the cache.
        metadata: Parsed ``{key}.json`` object.
        has_phoneme_sidecar: Whether ``{key}.phonemes.txt`` was present.
    """

    key: str
    audio_path: Path
    metadata: dict[str, object]
    has_phoneme_sidecar: bool


def resolve_shards(source: Path, *, allow_unindexed: bool = False) -> ResolvedShards:
    """Resolve a shard source to the archives that belong to the dataset.

    Args:
        source: A shard directory, an ``index.json`` path, or (legacy) a glob
            such as ``shards/*.tar``.
        allow_unindexed: Accept sources without ``index.json`` (simple test
            shards, read in sorted glob order).

    Returns:
        The archives to read.

    Raises:
        DataError: If the index is malformed or does not match the files on
            disk, the source has no index and ``allow_unindexed`` is false, a
            glob sits next to an index, or nothing matches.
    """
    if source.name == INDEX_NAME and source.is_file():
        return _resolve_indexed(source)
    if source.is_dir():
        index_path = source / INDEX_NAME
        if index_path.exists() or index_path.is_symlink():
            return _resolve_indexed(index_path)
        paths = sorted(source.glob("*.tar"))
    else:
        if (source.parent / INDEX_NAME).exists():
            raise DataError(
                f"{source} is a glob next to {INDEX_NAME}; point at the directory so that "
                "only the indexed shards are read"
            )
        paths = sorted(source.parent.glob(source.name))
    if not paths:
        raise DataError(f"no tar shards found at {source}")
    if not allow_unindexed:
        raise DataError(
            f"{source} has no {INDEX_NAME}; read pipeline output through its index, or pass "
            "allow_unindexed=True for simple test shards"
        )
    logger.warning(
        "reading %d unindexed shards from %s (legacy mode: no checksum or completeness checks)",
        len(paths),
        source,
    )
    return ResolvedShards(
        shards=tuple(_legacy_ref(path) for path in paths),
        fingerprint=None,
        indexed=False,
    )


def _file_sha256(path: Path) -> str:
    """Stream a file's sha256."""
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
    except OSError as exc:
        raise DataError(f"cannot read {path}: {exc}") from exc
    return digest.hexdigest()


def _cache_tag(sha256: str) -> str:
    """Cache directory name derived only from content, never from file names."""
    return f"shard-{sha256[:24]}"


def _legacy_ref(path: Path) -> ShardRef:
    """Reference an unindexed archive; its cache tag comes from its checksum."""
    sha = _file_sha256(path)
    return ShardRef(path, _cache_tag(sha), None, sha)


def _resolve_indexed(index_path: Path) -> ResolvedShards:
    """Validate ``index.json`` and its archives; return them in index order."""
    try:
        index = read_index(index_path)
        verify_shards(index_path)
    except (ShardError, OSError, UnicodeDecodeError) as exc:
        raise DataError(f"shard index {index_path} is not usable: {exc}") from exc
    if not index.shards:
        raise DataError(f"shard index {index_path} lists no shards")
    refs = tuple(
        ShardRef(
            path=index_path.parent / info.name,
            tag=_cache_tag(info.sha256),
            num_samples=info.num_samples,
            sha256=info.sha256,
        )
        for info in index.shards
    )
    fingerprint = index.fingerprint
    if fingerprint is None:
        fingerprint = "shards-sha256:" + ",".join(info.sha256 for info in index.shards)
    return ResolvedShards(shards=refs, fingerprint=fingerprint, indexed=True)


def _same_or_nested(a: Path, b: Path) -> bool:
    """Return True when two resolved paths are equal or one contains the other."""
    ra, rb = a.resolve(), b.resolve()
    return ra == rb or ra.is_relative_to(rb) or rb.is_relative_to(ra)


def _previous_generation(dest: Path) -> Path:
    """Sibling that holds the replaced snapshot while a publication is in flight."""
    return dest.with_name(f"{dest.name}.old")


def recover_snapshot(dest: Path) -> bool:
    """Restore the previous snapshot generation after an interrupted publication.

    A publication moves the current snapshot to ``<dest>.old`` before the new
    one is renamed into place. If the process dies between the two renames,
    ``dest`` is missing and ``<dest>.old`` holds the last good generation;
    this puts it back, after verifying it against its index.

    Args:
        dest: The snapshot directory.

    Returns:
        True when a generation was restored.

    Raises:
        DataError: If ``<dest>.old`` exists without ``dest`` but is not an
            intact snapshot (it is left in place for inspection).
    """
    previous = _previous_generation(dest)
    if dest.exists() or not previous.is_dir():
        return False
    resolve_shards(previous)
    previous.rename(dest)
    logger.warning("restored the previous snapshot generation of %s", dest)
    return True


def copy_snapshot(source: Path, dest: Path) -> ResolvedShards:
    """Publish a verified copy of an indexed shard set (index plus listed archives only).

    Used to move pipeline output to or from Drive: unmanaged and stale
    archives next to the index are not copied, and ``dest`` never holds a
    mixture of old and new files. The copy is built in a uniquely named
    staging directory next to ``dest`` (index written last), verified
    against its checksums, then swapped in by two renames with the old
    generation parked at ``<dest>.old``. If the process dies between the
    renames, the next call (or ``recover_snapshot``) restores the old
    generation first. Only directories this call created are ever deleted;
    a pre-existing ``<dest>.old`` is an error, never removed.

    Args:
        source: Directory (or ``index.json``) of a pipeline shard set.
        dest: Destination directory; replaced as a whole when it exists.

    Returns:
        The resolved shards of the verified copy.

    Raises:
        DataError: If the source is not an intact indexed shard set, the
            trees overlap, a foreign ``<dest>.old`` is in the way, or the
            copy fails verification.
    """
    source_dir = source.parent if source.name == INDEX_NAME else source
    if _same_or_nested(source_dir, dest):
        raise DataError(f"source {source_dir} and destination {dest} overlap")
    recover_snapshot(source_dir)
    recover_snapshot(dest)
    resolved = resolve_shards(source_dir)
    if not resolved.indexed:
        raise DataError(f"{source} is not an indexed shard set; nothing to publish")
    previous = _previous_generation(dest)
    if previous.exists():
        raise DataError(f"{previous} already exists; inspect and remove it before publishing")
    dest.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{dest.name}.stage-", dir=dest.parent))
    try:
        for ref in resolved.shards:
            shutil.copyfile(ref.path, staging / ref.path.name)
        shutil.copyfile(source_dir / INDEX_NAME, staging / INDEX_NAME)  # commit point last
        copied = resolve_shards(staging)
        parked = False
        if dest.exists():
            dest.rename(previous)
            parked = True
        try:
            staging.rename(dest)
        except OSError:
            if parked:
                previous.rename(dest)  # keep the old snapshot if the swap fails
            raise
        if parked:
            shutil.rmtree(previous)
    except OSError as exc:
        raise DataError(f"cannot publish {source} to {dest}: {exc}") from exc
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return ResolvedShards(
        shards=tuple(
            ShardRef(dest / ref.path.name, ref.tag, ref.num_samples, ref.sha256)
            for ref in copied.shards
        ),
        fingerprint=copied.fingerprint,
        indexed=True,
    )


def extract_shard(ref: ShardRef, cache_dir: Path) -> list[ExtractedSample]:
    """Validate one archive and extract its audio into the cache.

    Args:
        ref: The archive to read.
        cache_dir: Extraction root; a per-archive subdirectory is used.

    Returns:
        Samples sorted by key.

    Raises:
        DataError: On unsafe, duplicate, ambiguous, oversize or incomplete
            members, undecodable metadata, a sample count that differs from
            the index, or an unusable cache directory.
    """
    members = _collect_members(ref.path)
    if ref.num_samples is not None and len(members) != ref.num_samples:
        raise DataError(
            f"{ref.path}: index promises {ref.num_samples} samples, archive holds {len(members)}"
        )
    target_dir = _prepare_cache_dir(cache_dir, ref.tag)
    samples: list[ExtractedSample] = []
    with tarfile.open(ref.path, "r:") as tar:
        for number, key in enumerate(sorted(members)):
            parts = members[key]
            audio_suffix = _audio_suffix(ref.path, key, parts)
            metadata = _read_metadata(tar, parts["json"], ref.path, key)
            if "phonemes.txt" in parts:
                _read_member(tar, parts["phonemes.txt"], ref.path).decode("utf-8")
            audio = _read_member(tar, parts[audio_suffix], ref.path)
            target = target_dir / f"{number:08d}.{audio_suffix}"
            _write_no_follow(target, audio)
            samples.append(ExtractedSample(key, target, metadata, "phonemes.txt" in parts))
    return samples


def _collect_members(path: Path) -> dict[str, dict[str, tarfile.TarInfo]]:
    """Group archive members by key after validating names, types and sizes."""
    groups: dict[str, dict[str, tarfile.TarInfo]] = {}
    try:
        with tarfile.open(path, "r:") as tar:
            for member in tar:
                key, suffix = _parse_member_name(path, member)
                limit = MAX_AUDIO_BYTES if suffix in _AUDIO_SUFFIXES else MAX_TEXT_BYTES
                if member.size > limit:
                    raise DataError(
                        f"{path}: member {member.name!r} is {member.size} bytes (limit {limit})"
                    )
                parts = groups.setdefault(key, {})
                if suffix in parts:
                    raise DataError(f"{path}: duplicate member {member.name!r}")
                parts[suffix] = member
    except (tarfile.TarError, OSError) as exc:
        raise DataError(f"{path}: cannot read tar archive: {exc}") from exc
    return groups


def _parse_member_name(path: Path, member: tarfile.TarInfo) -> tuple[str, str]:
    """Return (key, suffix) of a flat regular member or raise DataError."""
    name = member.name
    if not member.isreg():
        raise DataError(f"{path}: member {name!r} is not a regular file")
    unsafe = (
        not name
        or name.startswith(".")
        or "/" in name
        or "\\" in name
        or any(ord(char) < 32 or ord(char) == 127 for char in name)
    )
    if unsafe:
        raise DataError(f"{path}: unsafe or nested member name {name!r}")
    key, _, suffix = name.partition(".")
    if not key or suffix not in _ALL_SUFFIXES:
        raise DataError(f"{path}: unexpected member {name!r}")
    return key, suffix


def _audio_suffix(path: Path, key: str, parts: dict[str, tarfile.TarInfo]) -> str:
    """Pick the single audio suffix of a sample and check it is complete."""
    audio = [suffix for suffix in _AUDIO_SUFFIXES if suffix in parts]
    if len(audio) > 1:
        raise DataError(f"{path}: sample {key!r} has both flac and wav audio")
    if not audio or "json" not in parts:
        raise DataError(f"{path}: sample {key!r} needs an audio member and a .json member")
    return audio[0]


def _read_member(tar: tarfile.TarFile, member: tarfile.TarInfo, path: Path) -> bytes:
    """Read one member fully; its size was bounded when collected."""
    handle = tar.extractfile(member)
    if handle is None:
        raise DataError(f"{path}: cannot read member {member.name!r}")
    with handle:
        data = handle.read(member.size + 1)
    if len(data) != member.size:
        raise DataError(f"{path}: member {member.name!r} is truncated")
    return data


def _read_metadata(
    tar: tarfile.TarFile, member: tarfile.TarInfo, path: Path, key: str
) -> dict[str, object]:
    """Parse a sample's JSON metadata object."""
    raw = _read_member(tar, member, path)
    try:
        record = json.loads(raw.decode("utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise DataError(f"{path}: invalid metadata of {key!r}: {exc}") from exc
    if not isinstance(record, dict):
        raise DataError(f"{path}: metadata of {key!r} must be a JSON object")
    return cast(dict[str, object], record)


_SAFE_TAG = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")


def _prepare_cache_dir(cache_dir: Path, tag: str) -> Path:
    """Create the per-archive cache directory inside the cache root.

    Refuses special or non-plain tags, a symlinked directory, and any
    directory whose resolved location is not directly inside the root.
    """
    if not _SAFE_TAG.fullmatch(tag):
        raise DataError(f"unsafe cache tag {tag!r}")
    target = cache_dir / tag
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        if target.is_symlink():
            raise DataError(f"cache directory {target} is a symlink; refusing to extract into it")
        target.mkdir(exist_ok=True)
        if target.resolve().parent != cache_dir.resolve():
            raise DataError(f"cache directory {target} escapes the cache root {cache_dir}")
    except OSError as exc:
        raise DataError(f"cannot prepare cache directory {target}: {exc}") from exc
    return target


def _write_no_follow(target: Path, data: bytes) -> None:
    """Write a new file, replacing (never following) whatever sits at ``target``."""
    try:
        if target.is_symlink() or target.exists():
            target.unlink()
        fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL | _NO_FOLLOW, 0o600)
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
    except OSError as exc:
        raise DataError(f"cannot write cache file {target}: {exc}") from exc
