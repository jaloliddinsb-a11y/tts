"""Shared fixtures: synthetic Tajik audio/text samples as shards and manifests."""

import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

TEXTS = [
    "Салом",
    "Ман хубам",
    "Тоҷикистон",
    "Китоб мехонам",
    "Субҳ ба хайр",
    "Оҳанги нав",
]


@pytest.fixture
def tiny_data(tmp_path: Path) -> SimpleNamespace:
    """Write six synthetic tone/noise samples as tar shards and a JSONL manifest."""
    torch = pytest.importorskip("torch")
    sf = pytest.importorskip("soundfile")
    from multivoice_models.training.data import ShardSample, write_shard

    generator = torch.Generator().manual_seed(7)
    samples = []
    for i, text in enumerate(TEXTS):
        seconds = 0.5 + 0.1 * (i % 4)
        n = int(24000 * seconds)
        t = torch.arange(n, dtype=torch.float32) / 24000.0
        freq = 220.0 + 40.0 * i
        wav = 0.3 * torch.sin(2.0 * torch.pi * freq * t)
        wav = wav + 0.05 * torch.randn(n, generator=generator)
        ext = ".wav" if i % 2 == 0 else ".flac"
        fmt = "WAV" if ext == ".wav" else "FLAC"
        buffer = io.BytesIO()
        sf.write(buffer, wav.numpy(), 24000, format=fmt, subtype="PCM_16")
        samples.append(
            ShardSample(
                key=f"sample-{i:03d}",
                audio=buffer.getvalue(),
                audio_ext=ext,
                metadata={"text": text, "speaker": f"spk-{i % 2}"},
            )
        )
    shard_dir = tmp_path / "shards"
    write_shard(shard_dir / "train-000.tar", samples[:4])
    write_shard(shard_dir / "train-001.tar", samples[4:])

    manifest_dir = tmp_path / "manifest_audio"
    manifest_dir.mkdir()
    lines = []
    for sample in samples:
        audio_name = f"{sample.key}{sample.audio_ext}"
        (manifest_dir / audio_name).write_bytes(sample.audio)
        lines.append(json.dumps({"audio": f"manifest_audio/{audio_name}", **sample.metadata}))
    manifest = tmp_path / "train.jsonl"
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    dev = tmp_path / "dev.jsonl"
    dev.write_text("\n".join(lines[:2]) + "\n", encoding="utf-8")
    return SimpleNamespace(
        shard_dir=shard_dir,
        manifest=manifest,
        dev=dev,
        texts=TEXTS,
    )
