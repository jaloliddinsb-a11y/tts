"""Shared fixtures: synthetic Tajik data written by the real multivoice-data producer.

Shards are produced with ``multivoice_data.shard.write_shards`` (indexed
FLAC, ``.phonemes.txt`` sidecars, producer metadata with ``speaker_id``
and ``split``), so the reader is tested against the pipeline's actual
contract rather than a writer defined next to it. Tests reach the
builders through the ``kit`` fixture (the suite runs with importlib
import mode, so test modules cannot import sibling helper modules).
"""

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    from multivoice_data import ShardIndex

SAMPLE_RATE = 24000
TEXTS = [
    "Салом",
    "Ман хубам",
    "Тоҷикистон",
    "Китоб мехонам",
    "Субҳ ба хайр",
    "Оҳанги нав",
]


@dataclass(frozen=True)
class Spec:
    """One synthetic utterance to write.

    Attributes:
        key: Sample key (no dots).
        text: Raw text; also used as ``normalized_text``.
        speaker: Speaker id.
        split: ``train``/``dev``/``test`` or None.
    """

    key: str
    text: str
    speaker: str
    split: str | None


def tone(index: int, seconds: float | None = None) -> "NDArray[np.float64]":
    """Return a deterministic tone-plus-noise clip at 24 kHz."""
    import numpy as np

    rng = np.random.default_rng(7 + index)
    duration = seconds if seconds is not None else 0.5 + 0.1 * (index % 4)
    n = int(SAMPLE_RATE * duration)
    t = np.arange(n) / SAMPLE_RATE
    wave = 0.3 * np.sin(2.0 * np.pi * (220.0 + 40.0 * index) * t) + 0.05 * rng.standard_normal(n)
    return wave.astype(np.float64)


def metadata_for(spec: Spec, duration_s: float = 0.5) -> dict[str, object]:
    """Return producer-shaped metadata (``multivoice_data.Utterance.to_dict``)."""
    from multivoice_data import Utterance

    return Utterance(
        id=spec.key,
        audio_path=f"{spec.key}.wav",
        text=spec.text,
        normalized_text=spec.text.lower(),
        speaker_id=spec.speaker,
        language="tg",
        duration_s=duration_s,
        sample_rate=SAMPLE_RATE,
        source="synthetic",
        license="CC0-1.0",
        split=spec.split,
    ).to_dict()


def phoneme_sidecar(text: str) -> str:
    """Return the producer's flattened, space-separated phoneme sidecar."""
    from multivoice_text import Frontend

    words = Frontend("tg").process(text.lower()).phonemes
    return " ".join(phoneme for word in words for phoneme in word)


def build_archive(
    out_dir: Path,
    specs: list[Spec],
    *,
    prefix: str = "train",
    max_shard_count: int | None = 4,
    audio_format: str = "flac",
    fingerprint: str | None = "fp-test-0001",
) -> "ShardIndex":
    """Write specs with the real producer and return its index."""
    from multivoice_data import ShardSample, write_shards

    ordered = sorted(specs, key=lambda spec: spec.key)
    samples = [
        ShardSample(
            key=spec.key,
            audio=tone(i),
            sample_rate=SAMPLE_RATE,
            metadata=metadata_for(spec),
            phonemes=phoneme_sidecar(spec.text),
        )
        for i, spec in enumerate(ordered)
    ]
    return write_shards(
        samples,
        out_dir,
        prefix=prefix,
        max_shard_count=max_shard_count,
        audio_format=audio_format,
        fingerprint=fingerprint,
    )


def train_specs() -> list[Spec]:
    return [Spec(f"sample-{i:03d}", text, f"spk-{i % 2}", "train") for i, text in enumerate(TEXTS)]


MIXED_SPECS = [
    Spec("a-001", "Салом", "spk-a", "train"),
    Spec("a-002", "Ман хубам", "spk-a", "train"),
    Spec("b-001", "Тоҷикистон", "spk-b", "train"),
    Spec("b-002", "Китоб мехонам", "spk-b", "train"),
    Spec("c-001", "Субҳ ба хайр", "spk-c", "dev"),
    Spec("c-002", "Оҳанги нав", "spk-c", "dev"),
    Spec("d-001", "Салом ба ҳама", "spk-d", "test"),
    Spec("d-002", "Хайр", "spk-d", "test"),
]


@pytest.fixture
def tiny_data(tmp_path: Path) -> SimpleNamespace:
    """Six synthetic samples as a producer-written indexed archive and JSONL manifests."""
    pytest.importorskip("torch")
    pytest.importorskip("multivoice_data")
    specs = train_specs()
    shard_dir = tmp_path / "shards"
    index = build_archive(shard_dir, specs, max_shard_count=4)

    audio_dir = tmp_path / "manifest_audio"
    audio_dir.mkdir()
    sf = pytest.importorskip("soundfile")

    lines: list[str] = []
    dev_lines: list[str] = []
    for i, spec in enumerate(specs):
        sf.write(audio_dir / f"{spec.key}.flac", tone(i), SAMPLE_RATE, subtype="PCM_16")
        record = {
            "audio_path": f"manifest_audio/{spec.key}.flac",
            "text": spec.text,
            "speaker_id": spec.speaker,
        }
        lines.append(json.dumps({**record, "split": "train"}))
        if i < 2:
            dev_lines.append(json.dumps({**record, "split": "dev"}))
    manifest = tmp_path / "train.jsonl"
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    dev = tmp_path / "dev.jsonl"
    dev.write_text("\n".join(dev_lines) + "\n", encoding="utf-8")
    return SimpleNamespace(
        shard_dir=shard_dir,
        manifest=manifest,
        dev=dev,
        texts=TEXTS,
        index=index,
    )


@pytest.fixture
def mixed_archive(tmp_path: Path) -> SimpleNamespace:
    """A pipeline output with all splits, plus a stale and an unmanaged tar next to it.

    ``train-00009.tar`` is a valid shard of an earlier publication that the current
    index no longer lists; ``unrelated.tar`` is another dataset's archive. Neither
    may be read.
    """
    pytest.importorskip("multivoice_data")
    shard_dir = tmp_path / "work" / "shards"
    index = build_archive(shard_dir, MIXED_SPECS, max_shard_count=3)
    stale_dir = tmp_path / "stale"
    build_archive(
        stale_dir,
        [Spec("old-001", "Куҳна", "spk-old", "train")],
        prefix="train",
    )
    (shard_dir / "train-00009.tar").write_bytes((stale_dir / "train-00000.tar").read_bytes())
    other_dir = tmp_path / "other"
    build_archive(other_dir, [Spec("zzz-001", "Бегона", "spk-zzz", "train")], prefix="other")
    (shard_dir / "unrelated.tar").write_bytes((other_dir / "other-00000.tar").read_bytes())
    return SimpleNamespace(
        shard_dir=shard_dir,
        index=index,
        specs=MIXED_SPECS,
        cache=tmp_path / "cache",
    )


@pytest.fixture
def manifest_writer(tmp_path: Path) -> Callable[[list[Spec]], Path]:
    """Return a function that writes a pipeline JSONL manifest (``audio_path`` field)."""
    sf = pytest.importorskip("soundfile")
    from multivoice_data import Utterance, write_manifest

    def write(specs: list[Spec]) -> Path:
        directory = tmp_path / "pipeline_manifest"
        directory.mkdir(exist_ok=True)
        utterances = []
        for i, spec in enumerate(specs):
            sf.write(directory / f"{spec.key}.wav", tone(i), SAMPLE_RATE, subtype="PCM_16")
            utterances.append(
                Utterance(
                    id=spec.key,
                    audio_path=f"{spec.key}.wav",
                    text=spec.text,
                    normalized_text=spec.text.lower(),
                    speaker_id=spec.speaker,
                    language="tg",
                    duration_s=0.5,
                    sample_rate=SAMPLE_RATE,
                    source="synthetic",
                    license="CC0-1.0",
                    split=spec.split,
                )
            )
        path = directory / "accepted.jsonl"
        write_manifest(utterances, path)
        return path

    return write


@pytest.fixture
def kit() -> SimpleNamespace:
    """Builders for producer-written synthetic archives."""
    pytest.importorskip("multivoice_data")
    pytest.importorskip("soundfile")
    return SimpleNamespace(
        Spec=Spec,
        MIXED_SPECS=MIXED_SPECS,
        build_archive=build_archive,
        tone=tone,
    )
