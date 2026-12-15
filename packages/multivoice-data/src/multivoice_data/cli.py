"""CLI: multivoice-data segment|filter|shard|datasheet|run --config FILE.

The pipeline is configured with a TOML file (stdlib tomllib). Steps are
idempotent: audio-processing results are cached in work/cache.json
keyed by the sha256 of the input content plus the step parameters, and
sharding is skipped when the shard index already matches the manifest
hash. Progress goes to stdout; errors go to stderr with exit code 1.
"""

import argparse
import hashlib
import json
import sys
import tomllib
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import cast

import numpy as np
import soundfile as sf
from numpy.typing import NDArray

from multivoice_audio import normalize_loudness, resample
from multivoice_data.datasheet import generate_datasheet
from multivoice_data.errors import ConfigError, DataError
from multivoice_data.manifest import (
    Rejection,
    Utterance,
    assign_split,
    read_manifest,
    read_rejections,
    write_manifest,
    write_rejections,
)
from multivoice_data.quality import QualityPolicy, evaluate, normalize_text
from multivoice_data.shard import ShardSample, read_index, verify_shards, write_shards
from multivoice_data.vad import VadConfig, segment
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
    _check_keys(seg, {"min_duration_s", "max_duration_s"}, "segment")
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


def _content_hash(*parts: bytes) -> str:
    """Hash content parts into one cache key component."""
    return hashlib.sha256(b"\0".join(parts)).hexdigest()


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


def _segment_files_exist(work: Path, rows: object) -> bool:
    """Check that every audio file referenced by cached rows exists."""
    if not isinstance(rows, list):
        return False
    for row in rows:
        if not isinstance(row, dict):
            return False
        audio_path = cast(dict[str, object], row).get("audio_path")
        if not isinstance(audio_path, str) or not (work / audio_path).is_file():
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
    params = json.dumps(asdict(config.vad), sort_keys=True).encode("utf-8")
    entries: list[Utterance] = []
    for index, line in enumerate(transcripts, start=1):
        audio_path = config.recordings_dir / line.audio
        audio, sample_rate = _load_audio(audio_path)
        key = "segment:" + _content_hash(
            audio_path.read_bytes(),
            params,
            line.speaker_id.encode("utf-8"),
            line.text.encode("utf-8"),
            config.language.encode("utf-8"),
        )
        cached = cache.get(key)
        if cached is not None and _segment_files_exist(work, cached):
            rows = cast(list[dict[str, object]], cached)
            entries.extend(Utterance.from_dict(row) for row in rows)
            print(f"segment: {line.audio} (cached)")
            continue
        pieces = segment(
            audio,
            sample_rate,
            config=config.vad,
            min_duration_s=config.segment_min_s,
            max_duration_s=config.segment_max_s,
        )
        stem = Path(line.audio).stem
        new: list[Utterance] = []
        for i, piece in enumerate(pieces):
            ident = f"{stem}-{i:04d}"
            sf.write(segments_dir / f"{ident}.wav", piece.audio, sample_rate, subtype="PCM_16")
            new.append(
                Utterance(
                    id=ident,
                    audio_path=f"segments/{ident}.wav",
                    text=line.text if len(pieces) == 1 else "",
                    normalized_text="",
                    speaker_id=line.speaker_id,
                    language=config.language,
                    duration_s=piece.end_s - piece.start_s,
                    sample_rate=sample_rate,
                    source=config.source,
                    license=config.license,
                )
            )
        cache[key] = [u.to_dict() for u in new]
        entries.extend(new)
        print(f"segment: {line.audio} -> {len(new)} utterances ({index}/{len(transcripts)})")
    write_manifest(entries, work / "segments.jsonl")
    _save_cache(cache, cache_path)
    print(f"segment: {len(entries)} utterances total")


def _filter_cache_valid(work: Path, cached: dict[str, object]) -> bool:
    """Check that a cached filter result still has its audio on disk."""
    accepted = cached.get("accepted")
    if accepted is None:
        return True
    if not isinstance(accepted, dict):
        return False
    audio_path = cast(dict[str, object], accepted).get("audio_path")
    return isinstance(audio_path, str) and (work / audio_path).is_file()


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
        key = "filter:" + _content_hash(
            audio_path.read_bytes(),
            params,
            utterance.text.encode("utf-8"),
            utterance.speaker_id.encode("utf-8"),
        )
        cached = cache.get(key)
        if isinstance(cached, dict) and _filter_cache_valid(work, cached):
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
            audio, config.sample_rate, utterance.text, config.quality, config.language
        )
        entry: dict[str, object] = {"accepted": None, "rejected": None}
        if result.accepted:
            prepared = normalize_loudness(audio, target_lufs=config.target_lufs)
            sf.write(
                normalized_dir / f"{utterance.id}.wav",
                prepared,
                config.sample_rate,
                subtype="PCM_16",
            )
            updated = replace(
                utterance,
                audio_path=f"normalized/{utterance.id}.wav",
                normalized_text=normalize_text(utterance.text, config.language),
                duration_s=prepared.size / config.sample_rate,
                sample_rate=config.sample_rate,
                quality=result.metrics,
                split=assign_split(utterance.speaker_id, config.split_train, config.split_dev),
            )
            accepted.append(updated)
            entry["accepted"] = updated.to_dict()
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
    manifest_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    shards_dir = work / "shards"
    index_path = shards_dir / "index.json"
    if index_path.is_file():
        index = read_index(index_path)
        if index.manifest_sha256 == manifest_hash:
            verify_shards(index_path)
            print("shard: up to date (cached)")
            return
    samples: list[ShardSample] = []
    for utterance in utterances:
        audio, sample_rate = _load_audio(work / utterance.audio_path)
        phonemes: str | None = None
        if utterance.normalized_text and config.language in available_languages():
            words = phonemize(utterance.normalized_text, config.language)
            phonemes = " ".join(phoneme for word in words for phoneme in word)
        samples.append(
            ShardSample(
                key=utterance.id,
                audio=audio,
                sample_rate=sample_rate,
                metadata=utterance.to_dict(),
                phonemes=phonemes,
            )
        )
    index = write_shards(
        samples,
        shards_dir,
        max_shard_mb=config.shard_mb,
        audio_format=config.audio_format,
        manifest_sha256=manifest_hash,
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
