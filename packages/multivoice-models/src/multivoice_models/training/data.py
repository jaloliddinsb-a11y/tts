"""Dataset loading for the flow skeleton: JSONL manifests and tar shards.

Requires the ``train`` extra (torch, soundfile, multivoice-data). The
authoritative shard source is the ``multivoice-data`` pipeline output: a
directory with ``index.json``, whose listed archives are read in index
order after checksum verification (see ``training.shards``). Members are
``{key}.flac|wav``, ``{key}.json`` and an optional ``{key}.phonemes.txt``;
the metadata carries ``text``/``normalized_text``, ``speaker_id`` and
``split``. JSONL manifests use ``audio_path`` (pipeline) or ``audio``
(simple format) plus the same metadata fields.

Training text is always re-phonemized from ``normalized_text`` (else
``text``) with the same frontend as inference, so training and inference
share word boundaries (``<space>``); the ``.phonemes.txt`` sidecar is
recognized but not used for encoding. Only explicitly requested splits
are loaded: ``train`` for training, ``dev`` for evaluation, never
``test``. Audio is decoded with soundfile and must already match the
config sample rate (upstream resampling belongs to the data pipeline).
Mels are precomputed in memory at dataset build time, which fits smoke
tests and pilot shards; streaming decode is a later optimization.
"""

import hashlib
import io
import json
import logging
import random
import tarfile
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Self, cast

import soundfile as sf
import torch
from torch import Tensor

from multivoice_models.errors import DataError
from multivoice_models.flow.config import FlowConfig
from multivoice_models.flow.mel import MelSpectrogram, mel_frames
from multivoice_models.training.shards import ExtractedSample, extract_shard, resolve_shards
from multivoice_models.training.vocab import Vocab
from multivoice_text import Frontend

logger = logging.getLogger(__name__)

_AUDIO_EXTS = (".wav", ".flac")
TRAIN_SPLIT = "train"
DEV_SPLIT = "dev"
_LOADABLE_SPLITS = frozenset({TRAIN_SPLIT, DEV_SPLIT})
_KNOWN_SPLITS = frozenset({TRAIN_SPLIT, DEV_SPLIT, "test"})


@dataclass(frozen=True)
class Utterance:
    """One training utterance on disk.

    Attributes:
        key: Unique sample key (shard stem plus member key for shards).
        audio_path: Decoded-audio source path (wav or flac).
        text: Text to phonemize: ``normalized_text`` when present, else ``text``.
        phonemes: Optional pre-phonemized IPA sequence (simple manifests only).
        speaker: Speaker identifier (``speaker_id``, legacy ``speaker``).
        split: ``train``/``dev``/``test`` from the producer; None when absent.
    """

    key: str
    audio_path: Path
    text: str = ""
    phonemes: tuple[str, ...] = ()
    speaker: str = ""
    split: str | None = None


class UtteranceList(list[Utterance]):
    """Utterances plus the identity of the shard set they came from.

    Attributes:
        fingerprint: Digest of the producer fingerprint of the verified
            ``index.json``, the verified sha256 of every listed archive and
            the selected splits; None for JSONL manifests and unindexed
            (legacy) shards, whose identity is the content digest that
            ``FlowDataset.fingerprint`` always computes.
    """

    def __init__(self, items: Iterable[Utterance] = (), *, fingerprint: str | None = None) -> None:
        """Store the utterances and the dataset fingerprint."""
        super().__init__(items)
        self.fingerprint = fingerprint


@dataclass(frozen=True)
class ShardSample:
    """One sample to write into a legacy (unindexed) tar shard.

    Attributes:
        key: Member key; no dots or path separators.
        audio: Encoded audio bytes (wav or flac).
        audio_ext: ``.wav`` or ``.flac``.
        metadata: JSON sidecar contents (text/phonemes/speaker).
    """

    key: str
    audio: bytes
    audio_ext: str
    metadata: dict[str, object]


def load_manifest(
    path: Path,
    *,
    splits: Collection[str] = (TRAIN_SPLIT,),
    allow_unsplit: bool = False,
) -> UtteranceList:
    """Read a JSONL manifest of utterances for the requested splits.

    Each line carries ``audio_path`` (pipeline manifests) or ``audio``,
    ``text``/``normalized_text`` or ``phonemes``, ``speaker_id`` or
    ``speaker``, and ``split``.

    Args:
        path: Manifest path; relative audio paths resolve against its parent.
        splits: Splits to keep; ``train`` and/or ``dev`` (``test`` is refused).
        allow_unsplit: Keep records without ``split`` (legacy manifests),
            with a warning; otherwise they are an error.

    Returns:
        Utterances in file order, fingerprint None.

    Raises:
        DataError: On malformed lines, missing files, a forbidden split
            request, records without ``split``, or no matching records.
    """
    selection = _Selection.create(splits, allow_unsplit)
    utterances: list[Utterance] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise DataError(f"{path}:{number}: invalid JSON ({exc})") from exc
        where = f"{path}:{number}"
        if not isinstance(record, dict):
            raise DataError(f"{where}: expected a JSON object")
        fields = _read_fields(cast(dict[str, object], record), where)
        if not selection.keeps(fields.split, where):
            continue
        audio = _audio_reference(cast(dict[str, object], record), where)
        audio_path = path.parent / audio
        if not audio_path.is_file():
            raise DataError(f"{where}: audio file {audio_path} does not exist")
        key = str(record.get("id", record.get("key", Path(audio).stem)))
        utterances.append(fields.to_utterance(key, audio_path))
    selection.report(str(path))
    if not utterances:
        raise DataError(f"manifest {path} has no records for splits {sorted(selection.splits)}")
    return UtteranceList(utterances)


@dataclass(frozen=True)
class _Selection:
    """Which splits to keep and how to treat records without a split."""

    splits: frozenset[str]
    allow_unsplit: bool
    unsplit: list[int]

    @classmethod
    def create(cls, splits: Collection[str], allow_unsplit: bool) -> Self:
        """Validate a split request; ``test`` is never loadable."""
        requested = frozenset(splits)
        if not requested:
            raise DataError("at least one split must be requested")
        if "test" in requested:
            raise DataError("the 'test' split is held out and never loaded for training or dev")
        unknown = requested - _LOADABLE_SPLITS
        if unknown:
            raise DataError(f"unknown splits {sorted(unknown)}; use 'train' and/or 'dev'")
        return cls(requested, allow_unsplit, [])

    def keeps(self, split: str | None, where: str) -> bool:
        """Return True when a record with this split is selected."""
        if split is None:
            if not self.allow_unsplit:
                raise DataError(
                    f"{where}: record has no 'split'; pass allow_unsplit=True only for "
                    "legacy data without held-out splits"
                )
            self.unsplit.append(1)
            return True
        if split not in _KNOWN_SPLITS:
            raise DataError(f"{where}: invalid split {split!r}")
        return split in self.splits

    def report(self, source: str) -> None:
        """Warn once about records kept without a split."""
        if self.unsplit:
            logger.warning(
                "%d records from %s have no split and were kept (legacy mode): "
                "held-out leakage cannot be ruled out",
                len(self.unsplit),
                source,
            )


@dataclass(frozen=True)
class _Fields:
    """Validated metadata fields shared by manifests and shards."""

    text: str
    phonemes: tuple[str, ...]
    speaker: str
    split: str | None

    def to_utterance(self, key: str, audio_path: Path) -> Utterance:
        """Combine the fields with a key and an audio file."""
        return Utterance(
            key=key,
            audio_path=audio_path,
            text=self.text,
            phonemes=self.phonemes,
            speaker=self.speaker,
            split=self.split,
        )


def _string_field(record: dict[str, object], name: str, where: str) -> str:
    """Return an optional string field (empty when absent)."""
    value = record.get(name, "")
    if not isinstance(value, str):
        raise DataError(f"{where}: {name!r} must be a string")
    return value


def _read_fields(record: dict[str, object], where: str) -> _Fields:
    """Validate text, phonemes, speaker and split of one record."""
    normalized = _string_field(record, "normalized_text", where)
    text = normalized or _string_field(record, "text", where)
    phonemes = record.get("phonemes", [])
    if not isinstance(phonemes, list) or not all(isinstance(p, str) for p in phonemes):
        raise DataError(f"{where}: 'phonemes' must be a list of strings")
    if not text and not phonemes:
        raise DataError(f"{where}: needs 'normalized_text', 'text' or 'phonemes'")
    speaker = _string_field(record, "speaker_id", where) or _string_field(record, "speaker", where)
    split = record.get("split")
    if split is not None and not isinstance(split, str):
        raise DataError(f"{where}: 'split' must be a string or null")
    return _Fields(text, tuple(cast(list[str], phonemes)), speaker, split)


def _audio_reference(record: dict[str, object], where: str) -> str:
    """Return the manifest audio path from ``audio_path`` or legacy ``audio``."""
    primary = record.get("audio_path")
    legacy = record.get("audio")
    for name, value in (("audio_path", primary), ("audio", legacy)):
        if value is not None and (not isinstance(value, str) or not value):
            raise DataError(f"{where}: {name!r} must be a non-empty path string")
    if primary is not None and legacy is not None and primary != legacy:
        raise DataError(f"{where}: 'audio_path' and 'audio' disagree")
    chosen = primary if primary is not None else legacy
    if chosen is None:
        raise DataError(f"{where}: needs an 'audio_path' (or legacy 'audio') path string")
    return cast(str, chosen)


def load_shards(
    source: Path,
    cache_dir: Path,
    *,
    splits: Collection[str] = (TRAIN_SPLIT,),
    allow_unsplit: bool = False,
    allow_unindexed: bool = False,
) -> UtteranceList:
    """Read the shards of a dataset for the requested splits.

    With ``index.json`` present, exactly the archives it lists are read in
    index order after size and sha256 verification; a bad index is an
    error, never a reason to glob. Without an index, ``allow_unindexed``
    must opt into legacy glob reading (simple test shards).

    Args:
        source: Shard directory or ``index.json`` (or, legacy, a glob such
            as ``shards/*.tar``).
        cache_dir: Extraction target; reused across sessions.
        splits: Splits to keep; ``train`` and/or ``dev`` (``test`` is refused).
        allow_unsplit: Keep samples without ``split`` (legacy), with a warning.
        allow_unindexed: Accept a source without ``index.json``, with a warning.

    Returns:
        Utterances ordered by shard (index order), then member key, with the
        shard-set identity attached (see ``UtteranceList``; None for legacy sources).

    Raises:
        DataError: On a bad index, unsafe or inconsistent archives, a
            forbidden split request, samples without ``split``, or no samples
            for the requested splits.
    """
    selection = _Selection.create(splits, allow_unsplit)
    resolved = resolve_shards(source, allow_unindexed=allow_unindexed)
    utterances: list[Utterance] = []
    for ref in resolved.shards:
        for sample in extract_shard(ref, cache_dir):
            where = f"{ref.path}:{sample.key}"
            fields = _read_fields(sample.metadata, where)
            if selection.keeps(fields.split, where):
                utterances.append(_shard_utterance(ref.path.stem, sample, fields))
    selection.report(str(source))
    if not utterances:
        raise DataError(
            f"shards at {source} contain no samples for splits {sorted(selection.splits)}"
        )
    identity: str | None = None
    if resolved.indexed:
        payload = {
            "producer": resolved.fingerprint,
            "shards": [ref.sha256 for ref in resolved.shards],
            "splits": sorted(selection.splits),
        }
        identity = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
    return UtteranceList(utterances, fingerprint=identity)


def _shard_utterance(shard_stem: str, sample: ExtractedSample, fields: _Fields) -> Utterance:
    """Build the utterance of one extracted shard sample."""
    return fields.to_utterance(f"{shard_stem}/{sample.key}", sample.audio_path)


def write_shard(tar_path: Path, samples: Sequence[ShardSample]) -> None:
    """Write samples as a legacy WebDataset-style tar shard (no index, no splits).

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
            if not sample.key or any(c in sample.key for c in "./\\"):
                raise DataError(f"invalid shard key {sample.key!r}: no dots or path separators")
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
    """In-memory dataset of tokenized mels with per-sample frame lengths.

    Attributes:
        fingerprint: Ordered content digest of the selected records (key,
            split, speaker, text, token ids, sha256 of the audio file), seeded
            with the verified shard-set identity when the data came from an
            indexed archive. Two datasets with equal lengths but different
            text or audio differ.
        keys: Utterance keys in dataset order.
        speakers: Speaker ids in dataset order (empty string when unknown).
        lengths: Mel frame counts in dataset order.
    """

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
        source_identity = utterances.fingerprint if isinstance(utterances, UtteranceList) else None
        digest = hashlib.sha256(json.dumps(source_identity).encode("utf-8"))
        self.keys: list[str] = [utterance.key for utterance in utterances]
        self.speakers: list[str] = [utterance.speaker for utterance in utterances]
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
            record = [
                utterance.key,
                utterance.split,
                utterance.speaker,
                utterance.text,
                list(utterance.phonemes),
                ids,
                _file_sha256(utterance.audio_path),
            ]
            digest.update(json.dumps(record, ensure_ascii=False).encode("utf-8") + b"\n")
            self._items.append(FlowSample(tuple(ids), mel, utterance.speaker))
            self.lengths.append(int(mel.shape[0]))
        if not self._items:
            raise DataError("dataset is empty")
        self.fingerprint: str = digest.hexdigest()

    def __len__(self) -> int:
        """Return the number of samples."""
        return len(self._items)

    def __getitem__(self, index: int) -> FlowSample:
        """Return one sample by index."""
        return self._items[index]


def _file_sha256(path: Path) -> str:
    """Stream the sha256 of an audio file (its content identity)."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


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
