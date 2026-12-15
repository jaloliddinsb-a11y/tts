"""CLI: multivoice-data segment|filter|shard|datasheet|run --config FILE.

The pipeline is configured with a TOML file (stdlib tomllib). Steps are
idempotent: audio-processing results are cached in work/cache.json keyed
by the sha256 of every output-affecting input (audio content, file name,
provenance, utterance identity, and all relevant config values), and a
cached result is reused only while its output files still match their
recorded hashes. Sharding is skipped when the shard index fingerprint
(manifest, audio content hashes, and shard settings) is unchanged and all
checksums verify; a rebuild publishes a complete replacement shard set.
Progress goes to stdout; errors go to stderr with exit code 1.
"""

import argparse
import hashlib
import json
import sys
import tomllib
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import cast

import numpy as np
import soundfile as sf
from numpy.typing import NDArray

from multivoice_audio import normalize_loudness, resample
from multivoice_data.datasheet import generate_datasheet
from multivoice_data.errors import ConfigError, DataError, ShardError
from multivoice_data.manifest import (
    Rejection,
    Utterance,
    assign_split,
    read_manifest,
    read_rejections,
    write_manifest,
    write_rejections,
)
from multivoice_data.quality import (
    QualityPolicy,
    estimate_noise_floor_db,
    evaluate,
    normalize_text,
)
from multivoice_data.shard import (
    ShardIndex,
    ShardSample,
    read_index,
    reconcile_shards,
    verify_index_complete,
    verify_shards,
    write_shards,
)
from multivoice_data.vad import EnergyVad, Interval, VadConfig, segment
from multivoice_text import available_languages, phonemize


@dataclass(frozen=True)
class PipelineConfig:
    """Validated pipeline configuration.

    Attributes:
        recordings_dir: Directory with the input recordings.
        transcripts: TSV file: audio filename, speaker ID, text.
        language: BCP 47 language tag of the recordings.
        source: Source name recorded in the manifest and datasheet.
        license: Audio license recorded in the manifest.
        work_dir: Output directory for all pipeline artifacts.
        sample_rate: Target sample rate in Hz.
        target_lufs: Loudness normalization target.
        shard_mb: Target shard size in MB.
        audio_format: Shard audio format, "flac" or "wav".
        segment_min_s: Minimum segmented utterance length.
        segment_max_s: Maximum segmented utterance length.
        segment_noise_context_s: Silence kept around each segment for SNR.
        split_train: Train fraction of the speaker-hash split.
        split_dev: Dev fraction; test gets the remainder.
        vad: Detector parameters.
        quality: Quality-filter policy.
    """

    recordings_dir: Path
    transcripts: Path
    language: str
    source: str
    license: str
    work_dir: Path
    sample_rate: int = 24000
    target_lufs: float = -16.0
    shard_mb: float = 256.0
    audio_format: str = "flac"
    segment_min_s: float = 1.0
    segment_max_s: float = 15.0
    segment_noise_context_s: float = 0.3
    split_train: float = 0.9
    split_dev: float = 0.05
    vad: VadConfig = field(default_factory=VadConfig)
    quality: QualityPolicy = field(default_factory=QualityPolicy)


def _table(raw: object, section: str) -> dict[str, object]:
    """Require a TOML table."""
    if not isinstance(raw, dict):
        raise ConfigError(f"[{section}] must be a table")
    return cast(dict[str, object], raw)


def _check_keys(table: dict[str, object], allowed: set[str], section: str) -> None:
    """Reject unknown keys in a config section."""
    unknown = table.keys() - allowed
    if unknown:
        raise ConfigError(f"unknown keys in [{section}]: {sorted(unknown)}")


def _str(table: dict[str, object], key: str, section: str, default: str | None = None) -> str:
    """Read a non-empty string value."""
    value = table.get(key, default)
    if not isinstance(value, str) or not value:
        raise ConfigError(f"[{section}] {key} must be a non-empty string")
    return value


def _num(table: dict[str, object], key: str, section: str, default: float) -> float:
    """Read a numeric value (TOML integers are accepted)."""
    value = table.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"[{section}] {key} must be a number")
    return float(value)


def _int(table: dict[str, object], key: str, section: str, default: int) -> int:
    """Read an integer value."""
    value = table.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"[{section}] {key} must be an integer")
    return value


def _vad_from_table(table: dict[str, object]) -> VadConfig:
    """Build VadConfig from a config table, validating keys and types."""
    defaults = VadConfig()
    kwargs: dict[str, float] = {}
    for key, value in table.items():
        if not hasattr(defaults, key):
            raise ConfigError(f"unknown key vad.{key}")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigError(f"vad.{key} must be a number")
        kwargs[key] = float(value)
    return replace(defaults, **kwargs)


def _quality_from_table(table: dict[str, object]) -> QualityPolicy:
    """Build QualityPolicy from a config table, validating keys and types."""
    defaults = QualityPolicy()
    allowed = {f.name for f in fields(QualityPolicy)}
    floats: dict[str, float] = {}
    sample_rate = defaults.sample_rate
    for key, value in table.items():
        if key not in allowed:
            raise ConfigError(f"unknown key quality.{key}")
        if key == "sample_rate":
            if isinstance(value, bool) or not isinstance(value, int):
                raise ConfigError("quality.sample_rate must be an integer")
            sample_rate = value
        elif isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigError(f"quality.{key} must be a number")
        else:
            floats[key] = float(value)
    return QualityPolicy(
        min_duration_s=floats.get("min_duration_s", defaults.min_duration_s),
        max_duration_s=floats.get("max_duration_s", defaults.max_duration_s),
        max_clipping_ratio=floats.get("max_clipping_ratio", defaults.max_clipping_ratio),
        min_snr_db=floats.get("min_snr_db", defaults.min_snr_db),
        min_loudness_lufs=floats.get("min_loudness_lufs", defaults.min_loudness_lufs),
        max_loudness_lufs=floats.get("max_loudness_lufs", defaults.max_loudness_lufs),
        max_silence_ratio=floats.get("max_silence_ratio", defaults.max_silence_ratio),
        min_speech_rate=floats.get("min_speech_rate", defaults.min_speech_rate),
        max_speech_rate=floats.get("max_speech_rate", defaults.max_speech_rate),
        sample_rate=sample_rate,
    )


def load_config(path: Path) -> PipelineConfig:
    """Load and validate a pipeline TOML config.

    Relative paths resolve against the config file's directory.

    Args:
        path: Config file path.

    Returns:
        The validated configuration.

    Raises:
        ConfigError: On invalid TOML, unknown keys, or invalid values.
    """
    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"{path}: invalid TOML: {exc}") from exc
    unknown = raw.keys() - {"input", "output", "segment", "split", "vad", "quality"}
    if unknown:
        raise ConfigError(f"{path}: unknown sections {sorted(unknown)}")
    inp = _table(raw.get("input", {}), "input")
    out = _table(raw.get("output", {}), "output")
    seg = _table(raw.get("segment", {}), "segment")
    spl = _table(raw.get("split", {}), "split")
    _check_keys(inp, {"recordings_dir", "transcripts", "language", "source", "license"}, "input")
    _check_keys(
        out, {"work_dir", "sample_rate", "target_lufs", "shard_mb", "audio_format"}, "output"
    )
    _check_keys(seg, {"min_duration_s", "max_duration_s", "noise_context_s"}, "segment")
    _check_keys(spl, {"train", "dev"}, "split")
    base = path.parent
    audio_format = _str(out, "audio_format", "output", "flac")
    if audio_format not in {"flac", "wav"}:
        raise ConfigError("output.audio_format must be 'flac' or 'wav'")
    sample_rate = _int(out, "sample_rate", "output", 24000)
    if sample_rate <= 0:
        raise ConfigError("output.sample_rate must be positive")
    target_lufs = _num(out, "target_lufs", "output", -16.0)
    if target_lufs >= 0:
        raise ConfigError("output.target_lufs must be negative")
    shard_mb = _num(out, "shard_mb", "output", 256.0)
    if shard_mb <= 0:
        raise ConfigError("output.shard_mb must be positive")
    noise_context_s = _num(seg, "noise_context_s", "segment", 0.3)
    if noise_context_s < 0:
        raise ConfigError("segment.noise_context_s must be >= 0")
    return PipelineConfig(
        recordings_dir=base / _str(inp, "recordings_dir", "input"),
        transcripts=base / _str(inp, "transcripts", "input"),
        language=_str(inp, "language", "input"),
        source=_str(inp, "source", "input"),
        license=_str(inp, "license", "input"),
        work_dir=base / _str(out, "work_dir", "output", "work"),
        sample_rate=sample_rate,
        target_lufs=target_lufs,
        shard_mb=shard_mb,
        audio_format=audio_format,
        segment_min_s=_num(seg, "min_duration_s", "segment", 1.0),
        segment_max_s=_num(seg, "max_duration_s", "segment", 15.0),
        segment_noise_context_s=noise_context_s,
        split_train=_num(spl, "train", "split", 0.9),
        split_dev=_num(spl, "dev", "split", 0.05),
        vad=_vad_from_table(_table(raw.get("vad", {}), "vad")),
        quality=_quality_from_table(_table(raw.get("quality", {}), "quality")),
    )


@dataclass(frozen=True)
class _Transcript:
    """One transcripts.tsv line."""

    audio: str
    speaker_id: str
    text: str


def _read_transcripts(path: Path) -> list[_Transcript]:
    """Read the three-column TSV: audio filename, speaker ID, text."""
    entries: list[_Transcript] = []
    seen: set[str] = set()
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) != 3 or not parts[0] or not parts[1]:
            raise ConfigError(f"{path}:{number}: expected audio<TAB>speaker<TAB>text")
        if parts[0] in seen:
            raise ConfigError(f"{path}:{number}: duplicate audio file {parts[0]!r}")
        seen.add(parts[0])
        entries.append(_Transcript(audio=parts[0], speaker_id=parts[1], text=parts[2]))
    return entries


def _load_audio(path: Path) -> tuple[NDArray[np.float64], int]:
    """Read an audio file as float64 mono (channels are averaged)."""
    try:
        data, sample_rate = sf.read(path, dtype="float64", always_2d=True)
    except sf.SoundFileError as exc:
        # LibsndfileError is a RuntimeError, not an OSError; surface it as DataError.
        raise DataError(f"{path}: cannot read audio: {exc}") from exc
    audio = np.asarray(data, dtype=np.float64).mean(axis=1)
    return audio, int(sample_rate)


# Version of the segmentation result schema and semantics. It is part of the
# segment cache key and stored in every entry: bump it whenever segmentation
# output changes meaning (recording-level noise floor, full-coverage
# transcript check), so entries from earlier formats are recomputed.
_SEGMENT_CACHE_SCHEMA = 2
_SHARD_PREFIX = "shard"


def _content_hash(*parts: bytes) -> str:
    """Hash content parts into one cache key component."""
    return hashlib.sha256(b"\0".join(parts)).hexdigest()


def _file_sha256(path: Path) -> str:
    """Stream a file's sha256 checksum."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class _FixedIntervals:
    """Detector returning precomputed intervals, so VAD runs once per recording."""

    def __init__(self, intervals: list[Interval]) -> None:
        """Store the intervals to return."""
        self._intervals = intervals

    def speech_intervals(self, audio: NDArray[np.float64], sample_rate: int) -> list[Interval]:
        """Return the stored intervals regardless of the audio."""
        return self._intervals


def _load_cache(path: Path) -> dict[str, object]:
    """Load the step cache, or an empty one."""
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ConfigError(f"{path}: invalid cache JSON: {exc.msg}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: cache must be a JSON object")
    return cast(dict[str, object], data)


def _save_cache(cache: dict[str, object], path: Path) -> None:
    """Persist the step cache deterministically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(cache, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )


def _segment_cache_valid(work: Path, cached: object) -> bool:
    """Check a cached segmentation result.

    An entry is usable only when it was written by the current
    segmentation schema, every row carries the recording-level noise
    floor, and each output file still matches its recorded hash.
    """
    if not isinstance(cached, dict):
        return False
    entry = cast(dict[str, object], cached)
    if entry.get("schema") != _SEGMENT_CACHE_SCHEMA:
        return False
    rows = entry.get("rows")
    files = entry.get("files")
    if not isinstance(rows, list) or not isinstance(files, dict):
        return False
    hashes = cast(dict[str, object], files)
    for row in rows:
        if not isinstance(row, dict):
            return False
        row_fields = cast(dict[str, object], row)
        audio_path = row_fields.get("audio_path")
        noise_floor = row_fields.get("noise_floor_db")
        if not isinstance(audio_path, str) or isinstance(noise_floor, bool):
            return False
        if not isinstance(noise_floor, int | float):
            return False
        expected = hashes.get(audio_path)
        if not isinstance(expected, str):
            return False
        path = work / audio_path
        if not path.is_file() or _file_sha256(path) != expected:
            return False
    return True


def _step_segment(config: PipelineConfig) -> None:
    """Segment recordings into utterance WAVs and write segments.jsonl."""
    work = config.work_dir
    cache_path = work / "cache.json"
    cache = _load_cache(cache_path)
    transcripts = _read_transcripts(config.transcripts)
    segments_dir = work / "segments"
    segments_dir.mkdir(parents=True, exist_ok=True)
    params = json.dumps(
        {
            "vad": asdict(config.vad),
            "min_duration_s": config.segment_min_s,
            "max_duration_s": config.segment_max_s,
            "noise_context_s": config.segment_noise_context_s,
        },
        sort_keys=True,
    ).encode("utf-8")
    entries: list[Utterance] = []
    for index, line in enumerate(transcripts, start=1):
        audio_path = config.recordings_dir / line.audio
        audio, sample_rate = _load_audio(audio_path)
        key = f"segment-v{_SEGMENT_CACHE_SCHEMA}:" + _content_hash(
            audio_path.read_bytes(),
            params,
            line.audio.encode("utf-8"),
            line.speaker_id.encode("utf-8"),
            line.text.encode("utf-8"),
            config.language.encode("utf-8"),
            config.source.encode("utf-8"),
            config.license.encode("utf-8"),
        )
        cached = cache.get(key)
        if cached is not None and _segment_cache_valid(work, cached):
            rows = cast(dict[str, object], cached)["rows"]
            entries.extend(Utterance.from_dict(row) for row in cast(list[dict[str, object]], rows))
            print(f"segment: {line.audio} (cached)")
            continue
        intervals = EnergyVad(config.vad).speech_intervals(audio, sample_rate)
        pieces = segment(
            audio,
            sample_rate,
            vad=_FixedIntervals(intervals),
            min_duration_s=config.segment_min_s,
            max_duration_s=config.segment_max_s,
            noise_context_s=config.segment_noise_context_s,
        )
        # Coverage is judged against ALL detected speech, including bursts the
        # minimum-duration filter dropped, so a partial recording never
        # inherits the full transcript.
        everything = EnergyVad(replace(config.vad, min_speech_ms=0)).speech_intervals(
            audio, sample_rate
        )
        slack = config.vad.padding_ms / 1000.0 + 0.05
        complete = len(pieces) == 1 and all(
            pieces[0].start_s <= iv.start_s + slack and pieces[0].end_s >= iv.end_s - slack
            for iv in everything
        )
        noise_floor = estimate_noise_floor_db(audio, sample_rate)
        stem = Path(line.audio).stem
        new: list[Utterance] = []
        files: dict[str, str] = {}
        for i, piece in enumerate(pieces):
            ident = f"{stem}-{i:04d}"
            rel = f"segments/{ident}.wav"
            sf.write(segments_dir / f"{ident}.wav", piece.audio, sample_rate, subtype="PCM_16")
            files[rel] = _file_sha256(work / rel)
            new.append(
                Utterance(
                    id=ident,
                    audio_path=rel,
                    text=line.text if complete else "",
                    normalized_text="",
                    speaker_id=line.speaker_id,
                    language=config.language,
                    duration_s=piece.end_s - piece.start_s,
                    sample_rate=sample_rate,
                    source=config.source,
                    license=config.license,
                    noise_floor_db=noise_floor,
                )
            )
        cache[key] = {
            "schema": _SEGMENT_CACHE_SCHEMA,
            "rows": [u.to_dict() for u in new],
            "files": files,
        }
        entries.extend(new)
        print(f"segment: {line.audio} -> {len(new)} utterances ({index}/{len(transcripts)})")
    write_manifest(entries, work / "segments.jsonl")
    _save_cache(cache, cache_path)
    print(f"segment: {len(entries)} utterances total")


def _filter_cache_valid(work: Path, cached: object) -> bool:
    """Check a cached filter result against its recorded output hash."""
    if not isinstance(cached, dict):
        return False
    entry = cast(dict[str, object], cached)
    output = entry.get("output")
    if output is None:
        return entry.get("rejected") is not None
    if not isinstance(output, dict):
        return False
    out = cast(dict[str, object], output)
    path = out.get("path")
    expected = out.get("sha256")
    if not isinstance(path, str) or not isinstance(expected, str):
        return False
    resolved = work / path
    return resolved.is_file() and _file_sha256(resolved) == expected


def _step_filter(config: PipelineConfig) -> None:
    """Filter segments, normalize accepted audio, write accepted/rejected."""
    work = config.work_dir
    cache_path = work / "cache.json"
    cache = _load_cache(cache_path)
    utterances = read_manifest(work / "segments.jsonl")
    normalized_dir = work / "normalized"
    normalized_dir.mkdir(parents=True, exist_ok=True)
    params = json.dumps(
        {
            "quality": asdict(config.quality),
            "sample_rate": config.sample_rate,
            "target_lufs": config.target_lufs,
            "train": config.split_train,
            "dev": config.split_dev,
            "language": config.language,
        },
        sort_keys=True,
    ).encode("utf-8")
    accepted: list[Utterance] = []
    rejected: list[Rejection] = []
    for index, utterance in enumerate(utterances, start=1):
        audio_path = work / utterance.audio_path
        # The whole manifest row is hashed: filtering copies its provenance
        # (source, license, speaker, text, noise floor) into the output.
        row_json = json.dumps(utterance.to_dict(), sort_keys=True, ensure_ascii=False)
        key = "filter:" + _content_hash(audio_path.read_bytes(), params, row_json.encode("utf-8"))
        cached = cache.get(key)
        if cached is not None and _filter_cache_valid(work, cached):
            row = cast(dict[str, object], cached)
            if row.get("accepted") is not None:
                accepted.append(Utterance.from_dict(cast(dict[str, object], row["accepted"])))
            if row.get("rejected") is not None:
                rejected.append(Rejection.from_dict(cast(dict[str, object], row["rejected"])))
            print(f"filter: {utterance.id} (cached)")
            continue
        audio, sample_rate = _load_audio(audio_path)
        audio = resample(audio, sample_rate, config.sample_rate)
        result = evaluate(
            audio,
            config.sample_rate,
            utterance.text,
            config.quality,
            config.language,
            noise_floor_db=utterance.noise_floor_db,
        )
        entry: dict[str, object] = {"accepted": None, "rejected": None, "output": None}
        if result.accepted:
            prepared = normalize_loudness(audio, target_lufs=config.target_lufs)
            rel = f"normalized/{utterance.id}.wav"
            sf.write(
                normalized_dir / f"{utterance.id}.wav",
                prepared,
                config.sample_rate,
                subtype="PCM_16",
            )
            updated = replace(
                utterance,
                audio_path=rel,
                normalized_text=normalize_text(utterance.text, config.language),
                duration_s=prepared.size / config.sample_rate,
                sample_rate=config.sample_rate,
                quality=result.metrics,
                split=assign_split(utterance.speaker_id, config.split_train, config.split_dev),
            )
            accepted.append(updated)
            entry["accepted"] = updated.to_dict()
            entry["output"] = {"path": rel, "sha256": _file_sha256(work / rel)}
            print(f"filter: {utterance.id} accepted ({index}/{len(utterances)})")
        else:
            rejection = Rejection(
                id=utterance.id, audio_path=utterance.audio_path, reasons=result.reasons
            )
            rejected.append(rejection)
            entry["rejected"] = rejection.to_dict()
            reasons = ", ".join(result.reasons)
            print(f"filter: {utterance.id} rejected: {reasons} ({index}/{len(utterances)})")
        cache[key] = entry
    write_manifest(accepted, work / "accepted.jsonl")
    write_rejections(rejected, work / "rejected.jsonl")
    _save_cache(cache, cache_path)
    print(f"filter: {len(accepted)} accepted, {len(rejected)} rejected")


def _step_shard(config: PipelineConfig) -> None:
    """Write accepted utterances to WebDataset shards with an index."""
    work = config.work_dir
    manifest_path = work / "accepted.jsonl"
    utterances = read_manifest(manifest_path)
    manifest_bytes = manifest_path.read_bytes()
    manifest_hash = hashlib.sha256(manifest_bytes).hexdigest()
    ordered = sorted(utterances, key=lambda u: u.id)
    settings = json.dumps(
        {
            "shard_mb": config.shard_mb,
            "audio_format": config.audio_format,
            "language": config.language,
            "prefix": _SHARD_PREFIX,
        },
        sort_keys=True,
    ).encode("utf-8")
    parts = [manifest_bytes, settings]
    for utterance in ordered:
        parts.append(utterance.id.encode("utf-8"))
        parts.append(_file_sha256(work / utterance.audio_path).encode("utf-8"))
    fingerprint = _content_hash(*parts)
    shards_dir = work / "shards"
    index_path = shards_dir / "index.json"
    existing: ShardIndex | None = None
    if index_path.is_file():
        try:
            existing = read_index(index_path)
        except ShardError:
            existing = None
    if existing is not None and existing.fingerprint == fingerprint:
        verify_shards(index_path)
        try:
            # Reconciliation deletes files, so it may only trust an index
            # that provably lists every sample of the accepted manifest.
            verify_index_complete(index_path, {u.id for u in ordered})
        except ShardError as exc:
            print(f"shard: index is incomplete ({exc}); rebuilding")
        else:
            removed = reconcile_shards(shards_dir, existing, _SHARD_PREFIX)
            if removed:
                print(f"shard: removed {len(removed)} obsolete shard files")
            print("shard: up to date (cached)")
            return

    def samples() -> Iterator[ShardSample]:
        """Load and yield one sample at a time, in sorted key order."""
        for utterance in ordered:
            audio, sample_rate = _load_audio(work / utterance.audio_path)
            phonemes: str | None = None
            if utterance.normalized_text and config.language in available_languages():
                words = phonemize(utterance.normalized_text, config.language)
                phonemes = " ".join(phoneme for word in words for phoneme in word)
            yield ShardSample(
                key=utterance.id,
                audio=audio,
                sample_rate=sample_rate,
                metadata=utterance.to_dict(),
                phonemes=phonemes,
            )

    index = write_shards(
        samples(),
        shards_dir,
        prefix=_SHARD_PREFIX,
        max_shard_mb=config.shard_mb,
        audio_format=config.audio_format,
        manifest_sha256=manifest_hash,
        fingerprint=fingerprint,
    )
    print(f"shard: {len(index.shards)} shards, {index.num_samples} samples")


def _step_datasheet(config: PipelineConfig) -> None:
    """Generate the datasheet from the accepted manifest and rejections."""
    work = config.work_dir
    utterances = read_manifest(work / "accepted.jsonl")
    rejected_path = work / "rejected.jsonl"
    rejections = read_rejections(rejected_path) if rejected_path.is_file() else []
    text = generate_datasheet(utterances, rejections, dataset_name=config.source)
    out_path = work / "datasheet.md"
    out_path.write_text(text, encoding="utf-8")
    print(f"datasheet: {out_path}")


def main(argv: list[str] | None = None) -> int:
    """Run the data pipeline CLI.

    Args:
        argv: Command-line arguments; defaults to sys.argv.

    Returns:
        0 on success, 1 on pipeline errors.
    """
    parser = argparse.ArgumentParser(
        prog="multivoice-data",
        description="Prepare speech training data: segment, filter, shard, datasheet.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    steps: dict[str, Callable[[PipelineConfig], None]] = {
        "segment": _step_segment,
        "filter": _step_filter,
        "shard": _step_shard,
        "datasheet": _step_datasheet,
    }
    for name in (*steps, "run"):
        command = sub.add_parser(name, help=f"run the {name} step")
        command.add_argument("--config", required=True, type=Path, help="pipeline TOML config")
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
        if args.command == "run":
            for step in steps.values():
                step(config)
        else:
            steps[args.command](config)
    except (DataError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0
