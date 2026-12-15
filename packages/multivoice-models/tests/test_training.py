"""End-to-end training: shards/manifests, resume, EMA, safetensors, CLI config."""

import dataclasses
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from multivoice_models import ConfigError, FlowConfig
from multivoice_models.errors import DataError
from multivoice_models.training.config import (
    CheckpointConfig,
    DataConfig,
    OptimConfig,
    TrainConfig,
    load_train_config,
)
from multivoice_models.training.vocab import Vocab
from multivoice_text import Frontend
from multivoice_text.languages.tg.phonemes import INVENTORY

torch = pytest.importorskip("torch")

# Torch-gated imports must follow importorskip so the module skips without torch.
from multivoice_models.flow.model import FlowModel  # noqa: E402
from multivoice_models.training.checkpoint import (  # noqa: E402
    export_safetensors,
    latest_checkpoint,
    load_flow_model,
)
from multivoice_models.training.data import BucketBatchSampler, FlowSample, collate  # noqa: E402
from multivoice_models.training.trainer import EMA, Trainer  # noqa: E402


def _config(base: Path, source: Path, max_steps: int = 20, dev: str | None = None) -> TrainConfig:
    return TrainConfig(
        data=DataConfig(train=str(source), dev=dev, batch_size=2),
        checkpoint=CheckpointConfig(dir=str(base / "ckpt"), every_steps=10, keep_last=3),
        optim=OptimConfig(max_steps=max_steps, lr=1e-3, warmup_steps=2),
        model=FlowConfig.tiny(),
        seed=1234,
        device="cpu",
        log_every_steps=5,
        eval_every_steps=1000,
        eval_samples=0,
    )


def test_train_20_steps_on_shards(tmp_path: Path, tiny_data: SimpleNamespace) -> None:
    trainer = Trainer(_config(tmp_path, tiny_data.shard_dir))
    trainer.fit()
    assert trainer.step == 20
    ckpt = latest_checkpoint(Path(trainer.config.checkpoint.dir))
    assert ckpt is not None
    assert ckpt.name == "step-00000020"
    assert (ckpt / "model.safetensors").is_file()
    assert (ckpt / "state.json").is_file()
    metrics = Path(trainer.config.checkpoint.dir) / "metrics.jsonl"
    records = [json.loads(line) for line in metrics.read_text(encoding="utf-8").splitlines()]
    assert records
    assert all(math.isfinite(r["loss"]) for r in records if "loss" in r)


def test_train_on_manifest(tmp_path: Path, tiny_data: SimpleNamespace) -> None:
    trainer = Trainer(_config(tmp_path, tiny_data.manifest, max_steps=4))
    trainer.fit()
    assert trainer.step == 4


def test_resume_matches_uninterrupted(tmp_path: Path, tiny_data: SimpleNamespace) -> None:
    class StopAt10(Trainer):
        def _optimizer_step(self) -> float:
            norm = super()._optimizer_step()
            if self.step >= 10:
                self.request_stop()
            return norm

    reference = Trainer(_config(tmp_path / "ref", tiny_data.shard_dir, max_steps=20))
    reference.fit()
    StopAt10(_config(tmp_path / "part", tiny_data.shard_dir, max_steps=20)).fit()
    resumed = Trainer(_config(tmp_path / "part", tiny_data.shard_dir, max_steps=20))
    resumed.fit(resume="auto")
    assert resumed.step == reference.step == 20
    ref_params = dict(reference.model.named_parameters())
    for name, param in resumed.model.named_parameters():
        torch.testing.assert_close(param, ref_params[name], atol=1e-5, rtol=1e-4)
    for name, shadow in resumed.ema.state_dict().items():
        torch.testing.assert_close(shadow, reference.ema.state_dict()[name], atol=1e-5, rtol=1e-4)


def test_stop_request_checkpoints(tmp_path: Path, tiny_data: SimpleNamespace) -> None:
    class StopTrainer(Trainer):
        def _optimizer_step(self) -> float:
            norm = super()._optimizer_step()
            if self.step >= 5:
                self.request_stop()
            return norm

    trainer = StopTrainer(_config(tmp_path, tiny_data.shard_dir))
    trainer.fit()
    assert trainer.step == 5
    ckpt = latest_checkpoint(Path(trainer.config.checkpoint.dir))
    assert ckpt is not None
    assert ckpt.name == "step-00000005"


def test_eval_records_dev_loss(tmp_path: Path, tiny_data: SimpleNamespace) -> None:
    base = _config(tmp_path, tiny_data.shard_dir, max_steps=10, dev=str(tiny_data.dev))
    config = dataclasses.replace(base, eval_every_steps=10, eval_samples=1)
    trainer = Trainer(config)
    trainer.fit()
    assert trainer.best_eval is not None
    metrics = Path(config.checkpoint.dir) / "metrics.jsonl"
    records = [json.loads(line) for line in metrics.read_text(encoding="utf-8").splitlines()]
    assert any("eval_loss" in r for r in records)


def test_ema_update_formula() -> None:
    model = FlowModel(FlowConfig.tiny(), Vocab.for_language().size)
    ema = EMA(model, 0.9)
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    with torch.no_grad():
        for p in model.parameters():
            p.add_(1.0)
    ema.update(model)
    for name, p in model.named_parameters():
        expected = 0.9 * before[name] + 0.1 * p.detach()
        torch.testing.assert_close(ema.shadow[name], expected)


def test_safetensors_export_round_trip(tmp_path: Path, tiny_data: SimpleNamespace) -> None:
    config = _config(tmp_path, tiny_data.shard_dir, max_steps=3)
    trainer = Trainer(config)
    trainer.fit()
    out_dir = tmp_path / "export"
    export_safetensors(trainer.model, trainer.vocab, config.model, out_dir)
    restored, vocab = load_flow_model(out_dir)
    assert vocab.tokens == trainer.vocab.tokens
    original = dict(trainer.model.named_parameters())
    for name, param in restored.named_parameters():
        torch.testing.assert_close(param, original[name])
    ckpt = latest_checkpoint(Path(config.checkpoint.dir))
    assert ckpt is not None
    from_ckpt, _ = load_flow_model(ckpt)
    for name, param in from_ckpt.named_parameters():
        torch.testing.assert_close(param, original[name])


def test_vocab_from_inventory() -> None:
    vocab = Vocab.for_language("tg")
    assert vocab.size == len(INVENTORY) + 3
    ids = vocab.encode_text("Салом", Frontend("tg"))
    assert ids
    assert all(0 <= i < vocab.size for i in ids)
    with pytest.raises(DataError):
        vocab.encode_phonemes(["not-a-phoneme"])
    with pytest.raises(ConfigError):
        Vocab.for_language("xx")


def test_bucket_sampler_deterministic() -> None:
    lengths = [5, 9, 2, 7, 3, 8, 1, 6, 4, 10, 2, 7]
    sampler = BucketBatchSampler(lengths, 3, seed=3, shuffle=True)
    assert sampler.batches(0) == sampler.batches(0)
    assert sampler.batches(0) == BucketBatchSampler(lengths, 3, seed=3, shuffle=True).batches(0)
    flat = sorted(i for batch in sampler.batches(0) for i in batch)
    assert flat == list(range(len(lengths)))
    for batch in sampler.batches(0):
        bucket_lengths = [lengths[i] for i in batch]
        assert bucket_lengths == sorted(bucket_lengths)
    ordered = BucketBatchSampler(lengths, 3, seed=3, shuffle=False).batches(0)
    assert ordered[0] == [6, 2, 10]


def test_collate_padding() -> None:
    a = FlowSample((1, 2, 3), torch.zeros(5, 4), "s")
    b = FlowSample((4,), torch.zeros(2, 4), "s")
    batch = collate([a, b], pad_id=0)
    assert batch.tokens.shape == (2, 3)
    assert batch.mel.shape == (2, 5, 4)
    assert batch.token_lengths.tolist() == [3, 1]
    assert batch.frame_lengths.tolist() == [5, 2]
    assert batch.tokens[1, 1:].tolist() == [0, 0]
    assert batch.mel[1, 2:].abs().sum() == 0


def test_load_toml_config(tmp_path: Path) -> None:
    path = tmp_path / "run.toml"
    path.write_text(
        "seed = 7\n"
        "[model]\n"
        'preset = "tiny"\n'
        "dit_layers = 2\n"
        "[data]\n"
        'train = "shards"\n'
        "batch_size = 2\n"
        "[optim]\n"
        "max_steps = 10\n"
        "warmup_steps = 1\n"
        "[checkpoint]\n"
        'dir = "ckpt"\n'
        "every_steps = 5\n",
        encoding="utf-8",
    )
    config = load_train_config(path)
    assert config.seed == 7
    assert config.model.dit_layers == 2
    assert config.model.dit_hidden == 128
    assert config.optim.max_steps == 10
    assert config.checkpoint.every_steps == 5


def test_load_toml_rejects_unknown_keys(tmp_path: Path) -> None:
    path = tmp_path / "bad.toml"
    path.write_text('bogus = 1\n[data]\ntrain = "x"\n[checkpoint]\ndir = "c"\n', encoding="utf-8")
    with pytest.raises(ConfigError):
        load_train_config(path)
