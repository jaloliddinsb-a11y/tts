"""Dataset loading for the flow skeleton: JSONL manifests and tar shards.

Requires the ``train`` extra (torch, soundfile). Shards follow the
WebDataset layout: ``{key}.wav`` or ``{key}.flac`` plus ``{key}.json``
with ``text`` (or pre-phonemized ``phonemes``) and optional ``speaker``.
Shard members are extracted to a cache directory once; audio is decoded
with soundfile and must already match the config sample rate (upstream
resampling belongs to the data pipeline). Mels are precomputed in memory
at dataset build time, which fits smoke tests and pilot shards; streaming
decode is a later optimization.
"""

import io
import json
import random
import tarfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Self, cast

import soundfile as sf
import torch
from torch import Tensor

from multivoice_models.errors import DataError
from multivoice_models.flow.config import FlowConfig
from multivoice_models.flow.mel import MelSpectrogram, mel_frames
from multivoice_models.training.vocab import Vocab
from multivoice_text import Frontend

_AUDIO_EXTS = (".wav", ".flac")


@dataclass(frozen=True)
class Utterance:
    """One training utterance on disk.

    Attributes:
        key: Unique sample key (shard stem plus member key for shards).
        audio_path: Decoded-audio source path (wav or flac).
        text: Raw text; used when ``phonemes`` is empty.
        phonemes: Optional pre-phonemized IPA sequence from the language pack.
        speaker: Speaker identifier; carried for the future speaker encoder.
    """

    key: str
    audio_path: Path
    text: str = ""
    phonemes: tuple[str, ...] = ()
    speaker: str = ""


@dataclass(frozen=True)
class ShardSample:
    """One sample to write into a tar shard.

    Attributes:
        key: Member key; must not contain path separators.
        audio: Encoded audio bytes (wav or flac).
        audio_ext: ``.wav`` or ``.flac``.
        metadata: JSON sidecar contents (text/phonemes/speaker).
    """

    key: str
    audio: bytes
    audio_ext: str
    metadata: dict[str, object]


def load_manifest(path: Path) -> list[Utterance]:
    """Read a JSONL manifest with ``audio``, ``text``/``phonemes``, ``speaker``.

    Args:
        path: Manifest path; relative audio paths resolve against its parent.

    Returns:
        Utterances in file order.

    Raises:
        DataError: On malformed lines or missing files.
    """
    utterances: list[Utterance] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise DataError(f"{path}:{number}: invalid JSON ({exc})") from exc
        utterances.append(_utterance_from_record(record, path.parent, f"{path}:{number}"))
    if not utterances:
        raise DataError(f"manifest {path} is empty")
    return utterances


def _utterance_from_record(record: object, base: Path, where: str) -> Utterance:
    """Validate one manifest/shard metadata record into an Utterance."""
    if not isinstance(record, dict):
        raise DataError(f"{where}: expected a JSON object")
    audio = record.get("audio")
    text = record.get("text", "")
    phonemes = record.get("phonemes", [])
    speaker = record.get("speaker", "")
    if not isinstance(audio, str) or not audio:
        raise DataError(f"{where}: 'audio' must be a non-empty path string")
    if not isinstance(text, str) or not isinstance(speaker, str):
        raise DataError(f"{where}: 'text' and 'speaker' must be strings")
    if not isinstance(phonemes, list) or not all(isinstance(p, str) for p in phonemes):
        raise DataError(f"{where}: 'phonemes' must be a list of strings")
    if not text and not phonemes:
        raise DataError(f"{where}: needs 'text' or 'phonemes'")
    audio_path = base / audio
    if not audio_path.is_file():
        raise DataError(f"{where}: audio file {audio_path} does not exist")
    key = str(record.get("key", Path(audio).stem))
    return Utterance(
        key=key,
        audio_path=audio_path,
        text=text,
        phonemes=tuple(phonemes),
        speaker=speaker,
    )


def load_shards(source: Path, cache_dir: Path) -> list[Utterance]:
    """Extract WebDataset-style tar shards to a cache and list utterances.

    Args:
        source: A directory of ``*.tar`` shards or a glob such as ``shards/*.tar``.
        cache_dir: Extraction target; reused across sessions.

    Returns:
        Utterances ordered by shard name, then member key.

    Raises:
        DataError: On missing shards, unpaired members, or bad metadata.
    """
    if source.is_dir():
        shard_paths = sorted(source.glob("*.tar"))
    else:
        shard_paths = sorted(source.parent.glob(source.name))
    if not shard_paths:
        raise DataError(f"no tar shards found at {source}")
    cache_dir.mkdir(parents=True, exist_ok=True)
    utterances: list[Utterance] = []
    for shard_path in shard_paths:
        utterances.extend(_load_one_shard(shard_path, cache_dir / shard_path.stem))
    if not utterances:
        raise DataError(f"shards at {source} contain no samples")
    return utterances


def _load_one_shard(shard_path: Path, cache_dir: Path) -> list[Utterance]:
    """Extract and validate one tar shard."""
    groups: dict[str, dict[str, tarfile.TarInfo]] = {}
    with tarfile.open(shard_path, "r:") as tar:
        for member in tar.getmembers():
            if not member.isfile():
                continue
            name = PurePosixPath(member.name).name
            stem, ext = _split_member(name, shard_path)
            groups.setdefault(stem, {})[ext] = member
        utterances: list[Utterance] = []
        cache_dir.mkdir(parents=True, exist_ok=True)
        for key in sorted(groups):
            parts = groups[key]
            audio_ext = next((ext for ext in _AUDIO_EXTS if ext in parts), None)
            if audio_ext is None or ".json" not in parts:
                raise DataError(f"{shard_path}: sample {key!r} needs an audio file and a .json")
            audio_member = parts[audio_ext]
            audio_path = cache_dir / f"{key}{audio_ext}"
            _extract(tar, audio_member, audio_path)
            json_member = parts[".json"]
            json_handle = tar.extractfile(json_member)
            if json_handle is None:
                raise DataError(f"{shard_path}: cannot read {json_member.name}")
            with json_handle:
                record = json.loads(json_handle.read().decode("utf-8"))
            if not isinstance(record, dict):
                raise DataError(f"{shard_path}: {key}.json must be a JSON object")
            record = {**record, "audio": audio_path.name, "key": f"{shard_path.stem}/{key}"}
            utterances.append(_utterance_from_record(record, cache_dir, f"{shard_path}:{key}"))
    return utterances


def _split_member(name: str, shard_path: Path) -> tuple[str, str]:
    """Split a member file name into key and validated extension."""
    stem, dot, ext = name.rpartition(".")
    if not dot or not stem or stem in (".", "..") or "/" in stem:
        raise DataError(f"{shard_path}: invalid member name {name!r}")
    ext = f".{ext.lower()}"
    if ext not in (*_AUDIO_EXTS, ".json"):
        raise DataError(f"{shard_path}: unsupported member extension {ext!r}")
    return stem, ext


def _extract(tar: tarfile.TarFile, member: tarfile.TarInfo, target: Path) -> None:
    """Extract one member to an explicit target path (no path traversal)."""
    handle = tar.extractfile(member)
    if handle is None:
        raise DataError(f"cannot read tar member {member.name}")
    with handle:
        target.write_bytes(handle.read())


def write_shard(tar_path: Path, samples: Sequence[ShardSample]) -> None:
    """Write samples as a WebDataset-style tar shard.

    Args:
        tar_path: Output ``.tar`` path; parent directories are created.
        samples: Samples with encoded audio and JSON metadata.

    Raises:
        DataError: On invalid keys/extensions or duplicate keys.
    """
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    with tarfile.open(tar_path, "w:") as tar:
        for sample in samples:
            if not sample.key or "/" in sample.key or sample.key in (".", ".."):
                raise DataError(f"invalid shard key {sample.key!r}")
            if sample.audio_ext not in _AUDIO_EXTS:
                raise DataError(f"unsupported audio extension {sample.audio_ext!r}")
            if sample.key in seen:
                raise DataError(f"duplicate shard key {sample.key!r}")
            seen.add(sample.key)
            audio_name = f"{sample.key}{sample.audio_ext}"
            _add_bytes(tar, audio_name, sample.audio)
            meta_name = f"{sample.key}.json"
            _add_bytes(tar, meta_name, json.dumps(sample.metadata).encode("utf-8"))


def _add_bytes(tar: tarfile.TarFile, name: str, payload: bytes) -> None:
    """Add one in-memory payload to an open tar archive."""
    info = tarfile.TarInfo(name=name)
    info.size = len(payload)
    tar.addfile(info, io.BytesIO(payload))


@dataclass(frozen=True)
class FlowSample:
    """One tokenized, mel-extracted training sample.

    Attributes:
        tokens: Phoneme token ids.
        mel: Log-mel of shape (frames, mel_bins).
        speaker: Speaker identifier (unused by the skeleton model).
    """

    tokens: tuple[int, ...]
    mel: Tensor
    speaker: str


@dataclass(frozen=True)
class FlowBatch:
    """A padded, bucketed batch.

    Attributes:
        tokens: Token ids of shape (B, L), padded with the pad id.
        token_lengths: Valid token counts, shape (B,).
        mel: Zero-padded log-mel of shape (B, T, mel_bins).
        frame_lengths: Valid frame counts, shape (B,).
    """

    tokens: Tensor
    token_lengths: Tensor
    mel: Tensor
    frame_lengths: Tensor

    def to(self, device: torch.device) -> Self:
        """Return the batch with all tensors moved to a device."""
        return type(self)(
            self.tokens.to(device),
            self.token_lengths.to(device),
            self.mel.to(device),
            self.frame_lengths.to(device),
        )


class FlowDataset:
    """In-memory dataset of tokenized mels with per-sample frame lengths."""

    def __init__(
        self,
        utterances: Sequence[Utterance],
        config: FlowConfig,
        vocab: Vocab,
        frontend: Frontend,
    ) -> None:
        """Tokenize text and extract mels for every utterance.

        Args:
            utterances: Audio/text pairs from a manifest or shards.
            config: Model config (sample rate and mel front end).
            vocab: Token vocabulary.
            frontend: Text frontend for the config language.

        Raises:
            DataError: On sample-rate mismatch, empty data, or audio shorter
                than its phoneme sequence.
        """
        extractor = MelSpectrogram(config)
        self._items: list[FlowSample] = []
        self.lengths: list[int] = []
        for utterance in utterances:
            info = sf.info(utterance.audio_path)
            if info.samplerate != config.sample_rate:
                raise DataError(
                    f"{utterance.key}: sample rate {info.samplerate} != {config.sample_rate}"
                )
            if utterance.phonemes:
                ids = vocab.encode_phonemes(utterance.phonemes)
            else:
                ids = vocab.encode_text(utterance.text, frontend)
            n_frames = mel_frames(info.frames, config.hop_length)
            if n_frames < len(ids):
                raise DataError(f"{utterance.key}: audio is shorter than its phoneme sequence")
            audio, _ = sf.read(utterance.audio_path, dtype="float32", always_2d=True)
            waveform = torch.from_numpy(audio).mean(dim=1)
            mel = cast(Tensor, extractor(waveform))
            self._items.append(FlowSample(tuple(ids), mel, utterance.speaker))
            self.lengths.append(int(mel.shape[0]))
        if not self._items:
            raise DataError("dataset is empty")

    def __len__(self) -> int:
        """Return the number of samples."""
        return len(self._items)

    def __getitem__(self, index: int) -> FlowSample:
        """Return one sample by index."""
        return self._items[index]


def collate(samples: Sequence[FlowSample], pad_id: int) -> FlowBatch:
    """Pad a list of samples into a batch with length masks."""
    b = len(samples)
    max_l = max(len(s.tokens) for s in samples)
    max_t = max(int(s.mel.shape[0]) for s in samples)
    bins = int(samples[0].mel.shape[1])
    tokens = torch.full((b, max_l), pad_id, dtype=torch.long)
    mel = torch.zeros(b, max_t, bins)
    token_lengths = torch.tensor([len(s.tokens) for s in samples], dtype=torch.long)
    frame_lengths = torch.tensor([int(s.mel.shape[0]) for s in samples], dtype=torch.long)
    for i, sample in enumerate(samples):
        tokens[i, : len(sample.tokens)] = torch.tensor(sample.tokens, dtype=torch.long)
        mel[i, : sample.mel.shape[0]] = sample.mel
    return FlowBatch(tokens, token_lengths, mel, frame_lengths)


class BucketBatchSampler:
    """Length-bucketed batching: sort by mel length, chunk, shuffle batches.

    The batch order for an epoch is a pure function of (seed, epoch), so
    resume can replay it exactly from the checkpointed data position.
    """

    def __init__(self, lengths: Sequence[int], batch_size: int, seed: int, shuffle: bool) -> None:
        """Store the bucketing inputs; batches are generated per epoch."""
        self._lengths = list(lengths)
        self._batch_size = batch_size
        self._seed = seed
        self._shuffle = shuffle

    def batches(self, epoch: int) -> list[list[int]]:
        """Return the epoch's batches as lists of dataset indices."""
        order = sorted(range(len(self._lengths)), key=lambda i: self._lengths[i])
        batches = [order[i : i + self._batch_size] for i in range(0, len(order), self._batch_size)]
        if self._shuffle:
            random.Random(self._seed + epoch).shuffle(batches)
        return batches
