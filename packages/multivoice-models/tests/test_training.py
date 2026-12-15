"""End-to-end training: shards/manifests, resume, EMA, safetensors, CLI config."""

import dataclasses
import hashlib
import json
import logging
import math
import os
import signal
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import pytest

from multivoice_models import ConfigError, FlowConfig
from multivoice_models.errors import CheckpointError, DataError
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
from multivoice_models.training import checkpoint as checkpoint_module  # noqa: E402
from multivoice_models.training import trainer as trainer_module  # noqa: E402
from multivoice_models.training.checkpoint import (  # noqa: E402
    cleanup_temporary,
    export_safetensors,
    is_complete,
    latest_checkpoint,
    list_checkpoints,
    load_checkpoint,
    load_flow_model,
    prune_checkpoints,
    save_checkpoint,
)
from multivoice_models.training.data import BucketBatchSampler, FlowSample, collate  # noqa: E402
from multivoice_models.training.trainer import EMA, StepOutcome, Trainer  # noqa: E402


def _config(
    base: Path,
    source: Path,
    max_steps: int = 20,
    dev: str | None = None,
    *,
    grad_accum: int = 1,
    every: int = 10,
    keep_last: int = 3,
    batch_size: int = 2,
    seed: int = 1234,
    shuffle: bool = True,
) -> TrainConfig:
    return TrainConfig(
        data=DataConfig(train=str(source), dev=dev, batch_size=batch_size, shuffle=shuffle),
        checkpoint=CheckpointConfig(dir=str(base / "ckpt"), every_steps=every, keep_last=keep_last),
        optim=OptimConfig(
            max_steps=max_steps,
            lr=1e-3,
            warmup_steps=min(2, max_steps - 1),
            grad_accum=grad_accum,
        ),
        model=FlowConfig.tiny(),
        seed=seed,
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
        def _optimizer_step(self) -> StepOutcome:
            outcome = super()._optimizer_step()
            if self.step >= 10:
                self.request_stop()
            return outcome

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
        def _optimizer_step(self) -> StepOutcome:
            outcome = super()._optimizer_step()
            if self.step >= 5:
                self.request_stop()
            return outcome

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


# --- helpers ---------------------------------------------------------------


def _digest(path: Path) -> dict[str, str]:
    """Hash every file of a checkpoint directory."""
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(path.iterdir())}


def _steps(directory: Path) -> list[int]:
    return sorted(int(p.name.removeprefix("step-")) for p in directory.glob("step-*"))


def _assert_same_weights(a: Trainer, b: Trainer) -> None:
    other = dict(b.model.named_parameters())
    for name, param in a.model.named_parameters():
        torch.testing.assert_close(param, other[name], atol=1e-5, rtol=1e-4)
    for name, shadow in a.ema.state_dict().items():
        torch.testing.assert_close(shadow, b.ema.state_dict()[name], atol=1e-5, rtol=1e-4)


def _stopping(at: int, base: type[Trainer] = Trainer) -> type[Trainer]:
    class StopAt(base):
        def _optimizer_step(self) -> StepOutcome:
            outcome = super()._optimizer_step()
            if self.step >= at:
                self.request_stop()
            return outcome

    return StopAt


class _Recording(Trainer):
    """Records the dataset indices of every micro-batch in order."""

    def __init__(self, config: TrainConfig) -> None:
        super().__init__(config)
        self.seen: list[list[int]] = []

    def _next_indices(self) -> list[int]:
        indices = super()._next_indices()
        self.seen.append(indices)
        return indices


# --- B4: accumulation is independent of the epoch --------------------------


@pytest.mark.parametrize(("grad_accum", "steps"), [(4, 3), (2, 4), (3, 2)])
def test_accumulation_carries_across_epochs(
    tmp_path: Path, tiny_data: SimpleNamespace, grad_accum: int, steps: int
) -> None:
    # 6 samples / batch 2 = 3 batches per epoch, so grad_accum=4 used to make
    # no optimizer step at all and grad_accum=2 dropped one batch per epoch.
    config = _config(tmp_path, tiny_data.shard_dir, max_steps=steps, grad_accum=grad_accum)
    trainer = _Recording(config)
    trainer.fit()
    assert trainer.step == steps
    assert len(trainer.seen) == steps * grad_accum
    for epoch in range((len(trainer.seen) + 2) // 3):
        expected = trainer.sampler.batches(epoch)
        assert trainer.seen[3 * epoch : 3 * epoch + 3] == expected[: len(trainer.seen[3 * epoch :])]
    assert trainer.epoch * 3 + trainer.batch_cursor == len(trainer.seen)


def test_resume_across_epoch_boundary_with_accumulation(
    tmp_path: Path, tiny_data: SimpleNamespace
) -> None:
    def config(base: Path) -> TrainConfig:
        return _config(base, tiny_data.shard_dir, max_steps=5, grad_accum=2, every=1)

    reference = Trainer(config(tmp_path / "ref"))
    reference.fit()
    partial = _stopping(2)(config(tmp_path / "part"))
    partial.fit()
    # Two groups of two micro-batches end inside the second epoch.
    assert (partial.epoch, partial.batch_cursor) == (1, 1)
    resumed = Trainer(config(tmp_path / "part"))
    resumed.fit(resume="auto")
    assert resumed.step == reference.step == 5
    _assert_same_weights(resumed, reference)


# --- M2: stop and interrupt handling ---------------------------------------


def test_stop_request_inside_group_finishes_the_step(
    tmp_path: Path, tiny_data: SimpleNamespace
) -> None:
    class StopMidGroup(Trainer):
        calls = 0

        def _micro_batch(self, weight: float) -> float:
            StopMidGroup.calls += 1
            if StopMidGroup.calls == 2:  # second micro-batch of the first group
                self.request_stop()
            return super()._micro_batch(weight)

    def config(base: Path) -> TrainConfig:
        return _config(base, tiny_data.shard_dir, max_steps=4, grad_accum=2, every=100)

    StopMidGroup.calls = 0
    interrupted = StopMidGroup(config(tmp_path / "part"))
    interrupted.fit()
    assert interrupted.step == 1
    assert StopMidGroup.calls == 2
    ckpt = latest_checkpoint(Path(interrupted.config.checkpoint.dir))
    assert ckpt is not None
    assert json.loads((ckpt / "state.json").read_text(encoding="utf-8"))["batch_cursor"] == 2
    reference = Trainer(config(tmp_path / "ref"))
    reference.fit()
    resumed = Trainer(config(tmp_path / "part"))
    resumed.fit(resume="auto")
    assert resumed.step == 4
    _assert_same_weights(resumed, reference)


def test_sigterm_is_deferred_to_the_step_boundary(
    tmp_path: Path, tiny_data: SimpleNamespace
) -> None:
    class Terminate(Trainer):
        calls = 0

        def _micro_batch(self, weight: float) -> float:
            Terminate.calls += 1
            if Terminate.calls == 2:
                os.kill(os.getpid(), signal.SIGTERM)
            return super()._micro_batch(weight)

    Terminate.calls = 0
    before = signal.getsignal(signal.SIGTERM)
    trainer = Terminate(_config(tmp_path, tiny_data.shard_dir, grad_accum=2, every=100))
    trainer.fit()
    assert trainer.step == 1
    assert Terminate.calls == 2
    assert signal.getsignal(signal.SIGTERM) is before
    assert _steps(Path(trainer.config.checkpoint.dir)) == [1]


def test_second_signal_aborts_without_saving(tmp_path: Path, tiny_data: SimpleNamespace) -> None:
    class Impatient(Trainer):
        calls = 0

        def _micro_batch(self, weight: float) -> float:
            Impatient.calls += 1
            if Impatient.calls == 3:
                os.kill(os.getpid(), signal.SIGTERM)
                os.kill(os.getpid(), signal.SIGTERM)
            return super()._micro_batch(weight)

    Impatient.calls = 0
    config = _config(tmp_path, tiny_data.shard_dir, grad_accum=2, every=1)
    trainer = Impatient(config)
    before = signal.getsignal(signal.SIGTERM)
    with pytest.raises(KeyboardInterrupt):
        trainer.fit()
    assert signal.getsignal(signal.SIGTERM) is before
    assert _steps(Path(config.checkpoint.dir)) == [1]


@pytest.mark.parametrize("where", ["accumulation", "optimizer"])
def test_hard_interrupt_keeps_the_last_committed_checkpoint(
    tmp_path: Path, tiny_data: SimpleNamespace, where: str
) -> None:
    snapshot: dict[str, str] = {}

    class Interrupted(Trainer):
        calls = 0

        def _micro_batch(self, weight: float) -> float:
            Interrupted.calls += 1
            if where == "accumulation" and Interrupted.calls == 6:  # mid third group
                snapshot.update(_digest(Path(self.config.checkpoint.dir) / "step-00000002"))
                raise KeyboardInterrupt
            return super()._micro_batch(weight)

        def _optimizer_step(self) -> StepOutcome:
            if where == "optimizer" and self.step == 2:
                snapshot.update(_digest(Path(self.config.checkpoint.dir) / "step-00000002"))
                raise KeyboardInterrupt
            return super()._optimizer_step()

    Interrupted.calls = 0
    config = _config(tmp_path, tiny_data.shard_dir, max_steps=10, grad_accum=2, every=2)
    with pytest.raises(KeyboardInterrupt):
        Interrupted(config).fit()
    directory = Path(config.checkpoint.dir)
    assert _steps(directory) == [2]
    assert _digest(directory / "step-00000002") == snapshot
    assert latest_checkpoint(directory) == directory / "step-00000002"


def test_interrupt_during_eval_restores_live_weights_and_mode(
    tmp_path: Path, tiny_data: SimpleNamespace
) -> None:
    base = _config(tmp_path, tiny_data.shard_dir, max_steps=3, dev=str(tiny_data.dev), every=100)
    config = dataclasses.replace(base, eval_every_steps=1000, eval_samples=1)

    class FailingSamples(Trainer):
        def _save_samples(self, generator: torch.Generator) -> None:
            raise KeyboardInterrupt

    trainer = FailingSamples(config)
    trainer.fit()
    assert trainer.model.training
    live = {n: p.detach().clone() for n, p in trainer.model.named_parameters()}
    # After training the EMA differs from the live weights, so a missing
    # restore would be visible.
    assert any(not torch.equal(trainer.ema.shadow[n], live[n]) for n in live)
    for training in (True, False):
        trainer.model.train(training)
        with pytest.raises(KeyboardInterrupt):
            trainer.evaluate()
        assert trainer.model.training is training
        for name, param in trainer.model.named_parameters():
            assert torch.equal(param, live[name])


# --- M3 / M4: checkpoint commit protocol and best retention ----------------


def test_final_save_does_not_rewrite_a_committed_step(
    tmp_path: Path, tiny_data: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[int, bool, int]] = []
    real = trainer_module.save_checkpoint

    def spy(directory: Path, step: int, *args: object, **kwargs: object) -> Path:
        state = directory / f"step-{step:08d}" / "state.json"
        before = state.stat().st_mtime_ns if state.exists() else -1
        path = real(directory, step, *args, **kwargs)
        calls.append((step, before >= 0, (path / "state.json").stat().st_mtime_ns - before))
        return path

    monkeypatch.setattr(trainer_module, "save_checkpoint", spy)
    # The last step coincides with a periodic save, so fit() asks twice.
    Trainer(_config(tmp_path, tiny_data.shard_dir, max_steps=10, every=5)).fit()
    assert [c[0] for c in calls] == [5, 10, 10]
    assert calls[2][1] is True
    assert calls[2][2] == 0  # existing directory untouched


def _scripted(losses: list[float]) -> type[Trainer]:
    class Scripted(Trainer):
        def _dev_loss(self, dev: trainer_module.FlowDataset) -> float:
            return losses.pop(0)

    return Scripted


def test_new_best_is_saved_immediately_with_misaligned_cadence(
    tmp_path: Path, tiny_data: SimpleNamespace
) -> None:
    base = _config(
        tmp_path, tiny_data.shard_dir, max_steps=12, dev=str(tiny_data.dev), every=100, keep_last=1
    )
    config = dataclasses.replace(base, eval_every_steps=3)
    trainer = _scripted([5.0, 2.0, 4.0, 3.0])(config)
    trainer.fit()
    directory = Path(config.checkpoint.dir)
    # Step 3 was a best that no periodic save covers; step 6 replaced it; the
    # newest checkpoint (12) is kept next to the best.
    assert _steps(directory) == [6, 12]
    assert trainer.best_eval == 2.0
    meta = json.loads((directory / "step-00000012" / "state.json").read_text(encoding="utf-8"))
    assert meta["best_step"] == 6
    assert meta["best_eval"] == 2.0


def test_failed_best_save_keeps_previous_best(
    tmp_path: Path, tiny_data: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    base = _config(
        tmp_path, tiny_data.shard_dir, max_steps=12, dev=str(tiny_data.dev), every=100, keep_last=1
    )
    config = dataclasses.replace(base, eval_every_steps=3)
    real = trainer_module.save_checkpoint

    def flaky(directory: Path, step: int, *args: object, **kwargs: object) -> Path:
        if step == 6:
            raise OSError("disk full")
        return real(directory, step, *args, **kwargs)

    monkeypatch.setattr(trainer_module, "save_checkpoint", flaky)
    trainer = _scripted([5.0, 2.0, 4.0, 3.0])(config)
    with pytest.raises(OSError, match="disk full"):
        trainer.fit()
    assert _steps(Path(config.checkpoint.dir)) == [3]
    assert (trainer.best_eval, trainer._best_step) == (5.0, 3)


def test_dev_loss_weights_every_element_equally(tmp_path: Path, tiny_data: SimpleNamespace) -> None:
    dev = tmp_path / "dev3.jsonl"
    lines = tiny_data.manifest.read_text(encoding="utf-8").splitlines()[:3]
    dev.write_text(
        "\n".join(line.replace('"train"', '"dev"') for line in lines) + "\n", encoding="utf-8"
    )
    config = _config(tmp_path, tiny_data.shard_dir, dev=str(dev))
    trainer = Trainer(config)
    assert trainer.dev is not None
    from multivoice_models.flow.matching import flow_matching_sums

    generator = torch.Generator().manual_seed(config.seed + 1)
    totals, counts, means = 0.0, 0.0, []
    sampler = trainer_module.BucketBatchSampler(trainer.dev.lengths, 2, config.seed, False)
    trainer.model.eval()
    with torch.no_grad():
        for indices in sampler.batches(0):
            batch = collate([trainer.dev[i] for i in indices], trainer.vocab.pad_id)
            squared, elements = flow_matching_sums(
                trainer.model,
                batch.mel,
                batch.frame_lengths,
                batch.tokens,
                batch.token_lengths,
                config.model.sigma_min,
                0.0,
                generator,
            )
            totals += float(squared)
            counts += float(elements)
            means.append(float(squared) / float(elements))
    trainer.model.train()
    assert len(means) == 2  # batches of 2 and 1 samples
    assert trainer.evaluate() == pytest.approx(totals / counts, rel=1e-6)
    assert totals / counts != pytest.approx(sum(means) / len(means), rel=1e-6)


def test_dev_sampling_uses_individual_frame_lengths(
    tmp_path: Path, tiny_data: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    base = _config(tmp_path, tiny_data.shard_dir, max_steps=1, dev=str(tiny_data.dev))
    trainer = Trainer(dataclasses.replace(base, eval_samples=2))
    seen: dict[str, object] = {}
    real = trainer_module.sample_flow

    def spy(*args: object, **kwargs: object) -> torch.Tensor:
        seen.update(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(trainer_module, "sample_flow", spy)
    assert trainer.dev is not None
    lengths = [trainer.dev.lengths[0], trainer.dev.lengths[1]]
    trainer.evaluate()
    frame_lengths = seen["frame_lengths"]
    assert isinstance(frame_lengths, torch.Tensor)
    assert frame_lengths.tolist() == lengths
    assert lengths[0] != lengths[1]


# --- M5: recipe restore / validation ---------------------------------------


def _recipe_variants() -> dict[str, Callable[[TrainConfig], TrainConfig]]:
    def optim(**kw: float) -> Callable[[TrainConfig], TrainConfig]:
        return lambda c: dataclasses.replace(c, optim=dataclasses.replace(c.optim, **kw))

    def data(**kw: object) -> Callable[[TrainConfig], TrainConfig]:
        return lambda c: dataclasses.replace(c, data=dataclasses.replace(c.data, **kw))

    return {
        "seed": lambda c: dataclasses.replace(c, seed=c.seed + 1),
        "batch_size": data(batch_size=3),
        "shuffle": data(shuffle=False),
        "grad_accum": optim(grad_accum=2),
        "max_steps": optim(max_steps=40),
        "lr": optim(lr=5e-4),
        "warmup": optim(warmup_steps=3),
        "min_lr_ratio": optim(min_lr_ratio=0.5),
        "weight_decay": optim(weight_decay=0.1),
        "clip_grad": optim(clip_grad=0.5),
    }


@pytest.mark.parametrize(
    "variant",
    [
        "seed",
        "batch_size",
        "shuffle",
        "grad_accum",
        "max_steps",
        "lr",
        "warmup",
        "min_lr_ratio",
        "weight_decay",
        "clip_grad",
    ],
)
def test_resume_rejects_a_changed_recipe(
    tmp_path: Path, tiny_data: SimpleNamespace, variant: str
) -> None:
    config = _config(tmp_path, tiny_data.shard_dir, max_steps=20, every=4)
    _stopping(4)(config).fit()
    changed = _recipe_variants()[variant](config)
    with pytest.raises(CheckpointError, match=r"different recipe.*allow_recipe_change"):
        Trainer(changed).fit(resume="auto")
    explicit = dataclasses.replace(changed, allow_recipe_change=True)
    resumed = Trainer(explicit)
    resumed._resume(latest_checkpoint(Path(config.checkpoint.dir)))
    assert resumed.step == 4
    if variant in ("seed", "batch_size", "shuffle"):
        assert resumed.batch_cursor == 0  # the saved cursor means nothing for a new order


def test_resume_rejects_a_different_dataset(tmp_path: Path, tiny_data: SimpleNamespace) -> None:
    class Fingerprinted(Trainer):
        fingerprint: str | None = "index-a"

        def _load_dataset(self, source: str, splits: tuple[str, ...]) -> trainer_module.FlowDataset:
            dataset = super()._load_dataset(source, splits)
            dataset.fingerprint = Fingerprinted.fingerprint
            return dataset

    config = _config(tmp_path, tiny_data.shard_dir, max_steps=10, every=2)
    _stopping(2, Fingerprinted)(config).fit()
    Fingerprinted.fingerprint = "index-b"
    with pytest.raises(CheckpointError, match=r"dataset\.fingerprint"):
        Fingerprinted(config).fit(resume="auto")
    Fingerprinted.fingerprint = "index-a"
    Fingerprinted(config).fit(resume="auto")  # same identity resumes cleanly
    # The same samples read without a pipeline index have no fingerprint.
    other = dataclasses.replace(
        config, data=dataclasses.replace(config.data, train=str(tiny_data.manifest))
    )
    with pytest.raises(CheckpointError, match="dataset"):
        Trainer(other).fit(resume="auto")


def test_resume_restores_the_recorded_recipe(tmp_path: Path, tiny_data: SimpleNamespace) -> None:
    config = _config(tmp_path, tiny_data.shard_dir, max_steps=6, every=2)
    _stopping(2)(config).fit()
    ckpt = latest_checkpoint(Path(config.checkpoint.dir))
    assert ckpt is not None
    recipe = json.loads((ckpt / "state.json").read_text(encoding="utf-8"))["recipe"]
    assert recipe["seed"] == 1234
    assert recipe["batch_size"] == 2
    assert recipe["shuffle"] is True
    assert recipe["grad_accum"] == 1
    assert recipe["schedule"] == {
        "lr": 1e-3,
        "min_lr_ratio": 0.1,
        "warmup_steps": 2,
        "max_steps": 6,
    }
    assert recipe["dataset"]["size"] == 6
    assert isinstance(recipe["dataset"]["fingerprint"], str)
    assert recipe["dataset"]["fingerprint"]


# --- M6: scaler state and skipped steps ------------------------------------


class _ScaledTrainer(Trainer):
    """CPU trainer with an active GradScaler so the fp16 code path is testable."""

    def _make_scaler(self) -> torch.amp.GradScaler:
        return torch.amp.GradScaler("cpu", enabled=True, init_scale=1024.0, growth_interval=2)


def _poison(trainer: Trainer, value: float) -> None:
    next(iter(trainer.model.parameters())).grad = torch.full_like(
        next(iter(trainer.model.parameters())), value
    )


def test_scaler_state_round_trips_through_the_checkpoint(
    tmp_path: Path, tiny_data: SimpleNamespace
) -> None:
    def config(base: Path) -> TrainConfig:
        return _config(base, tiny_data.shard_dir, max_steps=7, every=3)

    reference = _ScaledTrainer(config(tmp_path / "ref"))
    reference.fit()

    class StopScaled(_ScaledTrainer):
        def _optimizer_step(self) -> StepOutcome:
            outcome = super()._optimizer_step()
            if self.step >= 3:
                self.request_stop()
            return outcome

    partial = StopScaled(config(tmp_path / "part"))
    partial.fit()
    ckpt = latest_checkpoint(Path(partial.config.checkpoint.dir))
    assert ckpt is not None
    saved = json.loads((ckpt / "state.json").read_text(encoding="utf-8"))["scaler"]
    assert set(saved) >= {"scale", "growth_factor", "backoff_factor", "growth_interval"}
    assert saved["_growth_tracker"] == 1  # one clean step since the last growth
    assert saved["scale"] == 2048.0
    resumed = _ScaledTrainer(config(tmp_path / "part"))
    resumed.fit(resume="auto")
    assert resumed.scaler.state_dict() == reference.scaler.state_dict()
    _assert_same_weights(resumed, reference)


def test_overflow_skips_step_ema_and_schedule(tmp_path: Path, tiny_data: SimpleNamespace) -> None:
    trainer = _ScaledTrainer(_config(tmp_path, tiny_data.shard_dir))
    trainer.model.train()
    params_before = {n: p.detach().clone() for n, p in trainer.model.named_parameters()}
    ema_before = {n: t.clone() for n, t in trainer.ema.state_dict().items()}
    trainer._micro_batch(1.0)
    _poison(trainer, float("inf"))
    outcome = trainer._optimizer_step()
    assert outcome.applied is False
    assert (trainer.step, trainer.skipped_steps) == (0, 1)
    assert trainer.scaler.get_scale() == 512.0  # backed off
    for name, p in trainer.model.named_parameters():
        assert torch.equal(p, params_before[name])
    for name, t in trainer.ema.state_dict().items():
        assert torch.equal(t, ema_before[name])
    assert all(g["lr"] == trainer._lr_at(0) for g in trainer.optimizer.param_groups)
    # The retry applies the same learning rate and then advances the step.
    trainer._micro_batch(1.0)
    assert trainer._optimizer_step().applied is True
    assert trainer.step == 1


def test_training_continues_after_an_overflow(tmp_path: Path, tiny_data: SimpleNamespace) -> None:
    class OverflowOnce(_ScaledTrainer):
        poisoned = False

        def _optimizer_step(self) -> StepOutcome:
            if not OverflowOnce.poisoned:
                OverflowOnce.poisoned = True
                _poison(self, float("inf"))
            return super()._optimizer_step()

    OverflowOnce.poisoned = False
    trainer = OverflowOnce(_config(tmp_path, tiny_data.shard_dir, max_steps=4, every=100))
    trainer.fit()
    assert trainer.step == 4
    assert trainer.skipped_steps == 1
    ckpt = latest_checkpoint(Path(trainer.config.checkpoint.dir))
    assert ckpt is not None
    assert json.loads((ckpt / "state.json").read_text(encoding="utf-8"))["skipped_steps"] == 1


def test_nonfinite_gradients_without_scaler_are_skipped(
    tmp_path: Path, tiny_data: SimpleNamespace, caplog: pytest.LogCaptureFixture
) -> None:
    trainer = Trainer(_config(tmp_path, tiny_data.shard_dir))
    trainer.model.train()
    before = {n: p.detach().clone() for n, p in trainer.model.named_parameters()}
    trainer._micro_batch(1.0)
    _poison(trainer, float("nan"))
    with caplog.at_level(logging.WARNING):
        outcome = trainer._optimizer_step()
    assert outcome.applied is False
    assert "non-finite gradients" in caplog.text
    assert trainer.step == 0
    for name, p in trainer.model.named_parameters():
        assert torch.equal(p, before[name])
        assert trainer.ema.shadow[name].equal(before[name])
    assert all(p.grad is None for p in trainer.model.parameters())


def test_persistent_nonfinite_gradients_abort(tmp_path: Path, tiny_data: SimpleNamespace) -> None:
    class AlwaysNan(Trainer):
        def _optimizer_step(self) -> StepOutcome:
            _poison(self, float("nan"))
            return super()._optimizer_step()

    with pytest.raises(FloatingPointError):
        AlwaysNan(_config(tmp_path, tiny_data.shard_dir)).fit()


# --- runtime TOML validation -----------------------------------------------

_BASE_TOML = '[data]\ntrain = "x"\n[checkpoint]\ndir = "c"\n'


@pytest.mark.parametrize(
    "toml",
    [
        'device = "tpu"\n' + _BASE_TOML,
        'seed = "7"\n' + _BASE_TOML,
        "seed = 1.5\n" + _BASE_TOML,
        "seed = true\n" + _BASE_TOML,
        "log_every_steps = nan\n" + _BASE_TOML,
        'tensorboard = "yes"\n' + _BASE_TOML,
        '[model]\nprecision = "fp64"\n' + _BASE_TOML,
        '[model]\nsampler = "rk4"\n' + _BASE_TOML,
        "[model]\ndit_layers = true\n" + _BASE_TOML,
        '[model]\ndit_hidden = "128"\n' + _BASE_TOML,
        "[model]\nspeaker_prompt_seconds = [1.0]\n" + _BASE_TOML,
        "[model]\nema_decay = inf\n" + _BASE_TOML,
        '[model]\npreset = "huge"\n' + _BASE_TOML,
        '[data]\ntrain = "x"\nbatch_size = "4"\n[checkpoint]\ndir = "c"\n',
        '[data]\ntrain = 5\n[checkpoint]\ndir = "c"\n',
        '[data]\ntrain = "x"\nshuffle = 1\n[checkpoint]\ndir = "c"\n',
        _BASE_TOML + "[optim]\nlr = nan\n",
        _BASE_TOML + "[optim]\nmax_steps = 10.5\n",
        _BASE_TOML + "[optim]\nclip_grad = inf\n",
        _BASE_TOML + "optim = 3\n",
        '[data]\ntrain = "x"\n',
        '[checkpoint]\ndir = "c"\n[data]\n',
        "this is not toml\n",
        'model = "tiny"\n' + _BASE_TOML,
    ],
)
def test_load_toml_rejects_invalid_values(tmp_path: Path, toml: str) -> None:
    path = tmp_path / "bad.toml"
    path.write_text(toml, encoding="utf-8")
    with pytest.raises(ConfigError):
        load_train_config(path)


def test_load_toml_missing_file(tmp_path: Path) -> None:
    with pytest.raises(ConfigError):
        load_train_config(tmp_path / "nope.toml")


def test_load_toml_accepts_ints_for_floats_and_lists_for_tuples(tmp_path: Path) -> None:
    path = tmp_path / "ok.toml"
    path.write_text(
        _BASE_TOML + "[optim]\nlr = 1\n[model]\nspeaker_prompt_seconds = [2, 9]\nfmax = 8000\n",
        encoding="utf-8",
    )
    config = load_train_config(path)
    assert config.optim.lr == 1.0
    assert isinstance(config.optim.lr, float)
    assert config.model.speaker_prompt_seconds == (2.0, 9.0)
    assert config.model.fmax == 8000.0


# --- checkpoint commit protocol (M3) ---------------------------------------


def _save_small(directory: Path, step: int) -> Path:
    model = torch.nn.Linear(3, 2)
    optimizer = torch.optim.AdamW(model.parameters())
    ema = {name: p.detach().clone() for name, p in model.named_parameters()}
    return save_checkpoint(directory, step, model, ema, optimizer, {"note": "x"})


def test_committed_step_is_immutable(tmp_path: Path) -> None:
    first = _save_small(tmp_path, 10)
    before = _digest(first)
    stamp = (first / "state.json").stat().st_mtime_ns
    second = _save_small(tmp_path, 10)  # different random weights; must be skipped
    assert second == first
    assert _digest(first) == before
    assert (first / "state.json").stat().st_mtime_ns == stamp
    assert not [p for p in tmp_path.iterdir() if p.name.startswith(".")]


def test_discovery_requires_complete_checkpoints(tmp_path: Path) -> None:
    _save_small(tmp_path, 10)
    newer = _save_small(tmp_path, 20)
    assert latest_checkpoint(tmp_path) == newer
    (newer / "optimizer.safetensors").unlink()
    assert not is_complete(newer)
    assert latest_checkpoint(tmp_path) == tmp_path / "step-00000010"
    with pytest.raises(CheckpointError):
        load_checkpoint(newer)
    third = _save_small(tmp_path, 30)
    with (third / "ema.safetensors").open("r+b") as handle:
        handle.truncate(10)
    assert not is_complete(third)
    with pytest.raises(CheckpointError, match="incomplete"):
        load_checkpoint(third)
    assert [step for step, _ in list_checkpoints(tmp_path)] == [10]
    (tmp_path / "step-00000010" / "state.json").write_text("{not json", encoding="utf-8")
    assert latest_checkpoint(tmp_path) is None


def test_prune_touches_only_recognized_complete_directories(tmp_path: Path) -> None:
    for step in (10, 20, 30, 40):
        _save_small(tmp_path, step)
    foreign = tmp_path / "step-final"
    foreign.mkdir()
    (foreign / "keep.txt").write_text("mine", encoding="utf-8")
    partial = tmp_path / "step-00000005"
    partial.mkdir()
    (partial / "state.json").write_text("{}", encoding="utf-8")
    (tmp_path / "step-00000007").write_text("a file", encoding="utf-8")
    other = tmp_path / "notes"
    other.mkdir()
    removed = prune_checkpoints(tmp_path, keep_last=1, best_step=10)
    assert sorted(p.name for p in removed) == ["step-00000020", "step-00000030"]
    assert [step for step, _ in list_checkpoints(tmp_path)] == [10, 40]
    assert (foreign / "keep.txt").read_text(encoding="utf-8") == "mine"
    assert partial.is_dir()
    assert (tmp_path / "step-00000007").is_file()
    assert other.is_dir()
    assert not [p for p in tmp_path.iterdir() if p.name.startswith(".deleting")]


def test_failed_publish_keeps_previous_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    previous = _save_small(tmp_path, 10)
    before = _digest(previous)

    def broken_rename(src: object, dst: object) -> None:
        raise OSError("connection lost")

    monkeypatch.setattr(checkpoint_module.os, "rename", broken_rename)
    with pytest.raises(OSError, match="connection lost"):
        _save_small(tmp_path, 20)
    monkeypatch.undo()
    assert _digest(previous) == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["step-00000010"]
    assert latest_checkpoint(tmp_path) == previous


def test_save_refuses_to_replace_a_foreign_directory(tmp_path: Path) -> None:
    squatter = tmp_path / "step-00000010"
    squatter.mkdir()
    (squatter / "data.txt").write_text("precious", encoding="utf-8")
    with pytest.raises(CheckpointError, match="not a complete checkpoint"):
        _save_small(tmp_path, 10)
    assert (squatter / "data.txt").read_text(encoding="utf-8") == "precious"


def test_cleanup_removes_only_temporary_leftovers(tmp_path: Path) -> None:
    (tmp_path / ".tmp-step-00000003-99").mkdir()
    (tmp_path / ".deleting-step-00000002-99").mkdir()
    (tmp_path / "samples").mkdir()
    keep = _save_small(tmp_path, 5)
    cleanup_temporary(tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["samples", keep.name]


# --- run identity and checkpoint namespaces --------------------------------


def _state(path: Path) -> dict[str, object]:
    return json.loads((path / "state.json").read_text(encoding="utf-8"))


def test_fresh_run_is_rejected_in_a_directory_with_checkpoints(
    tmp_path: Path, tiny_data: SimpleNamespace
) -> None:
    config = _config(tmp_path, tiny_data.shard_dir, max_steps=4, every=2)
    run_a = Trainer(config)
    run_a.fit()
    directory = Path(config.checkpoint.dir)
    before = {p.name: _digest(p) for p in directory.glob("step-*")}
    run_b = Trainer(dataclasses.replace(config, seed=config.seed + 1))
    with pytest.raises(CheckpointError, match="run_name"):
        run_b.fit()
    assert {p.name: _digest(p) for p in directory.glob("step-*")} == before
    assert run_b.step == 0
    # A separate namespace is the explicit way to start another run.
    named = dataclasses.replace(config.checkpoint, run_name="second")
    run_c = Trainer(dataclasses.replace(config, seed=config.seed + 1, checkpoint=named))
    run_c.fit()
    assert _steps(directory / "second") == [2, 4]
    assert {p.name: _digest(p) for p in directory.glob("step-*")} == before
    assert _state(directory / "second" / "step-00000004")["run_id"] == run_c.run_id
    assert run_c.run_id != run_a.run_id


def test_same_step_of_another_run_is_never_taken_as_a_successful_save(tmp_path: Path) -> None:
    model = torch.nn.Linear(3, 2)
    optimizer = torch.optim.AdamW(model.parameters())
    ema = {n: p.detach().clone() for n, p in model.named_parameters()}
    meta = {"run_id": "run-a", "epoch": 0, "batch_cursor": 1, "recipe": {"seed": 1}}
    first = save_checkpoint(tmp_path, 10, model, ema, optimizer, meta)
    before = _digest(first)
    # Same run, same state: an idempotent no-op.
    assert save_checkpoint(tmp_path, 10, model, ema, optimizer, meta) == first
    with pytest.raises(CheckpointError, match="different run"):
        save_checkpoint(tmp_path, 10, model, ema, optimizer, {**meta, "run_id": "run-b"})
    with pytest.raises(CheckpointError, match="different state"):
        save_checkpoint(tmp_path, 10, model, ema, optimizer, {**meta, "batch_cursor": 2})
    with pytest.raises(CheckpointError, match="different run"):
        save_checkpoint(
            tmp_path, 10, model, ema, optimizer, {**meta, "recipe": {"seed": 2}, "run_id": "x"}
        )
    assert _digest(first) == before


def test_resuming_an_older_checkpoint_in_place_is_refused(
    tmp_path: Path, tiny_data: SimpleNamespace
) -> None:
    config = _config(tmp_path, tiny_data.shard_dir, max_steps=6, every=2)
    run_a = Trainer(config)
    run_a.fit()
    directory = Path(config.checkpoint.dir)
    before = {p.name: _digest(p) for p in directory.glob("step-*")}
    older = directory / "step-00000002"
    with pytest.raises(CheckpointError, match="not the newest"):
        Trainer(config).fit(resume=str(older))
    assert {p.name: _digest(p) for p in directory.glob("step-*")} == before

    # Forking into a fresh namespace is allowed and starts a new run.
    forked_cfg = dataclasses.replace(
        config, checkpoint=dataclasses.replace(config.checkpoint, run_name="fork")
    )
    forked = Trainer(forked_cfg)
    forked.fit(resume=str(older))
    assert forked.step == 6
    assert forked.run_id != run_a.run_id
    final = _state(directory / "fork" / "step-00000006")
    assert final["run_id"] == forked.run_id
    assert final["parent_run_id"] == run_a.run_id
    assert {p.name: _digest(p) for p in directory.glob("step-*")} == before
    # A used namespace cannot receive another fork.
    with pytest.raises(CheckpointError, match="unused"):
        Trainer(forked_cfg).fit(resume=str(older))


def test_plain_resume_keeps_the_run_identity(tmp_path: Path, tiny_data: SimpleNamespace) -> None:
    config = _config(tmp_path, tiny_data.shard_dir, max_steps=6, every=2)
    first = _stopping(2)(config)
    first.fit()
    resumed = Trainer(config)
    resumed.fit(resume="auto")
    assert resumed.run_id == first.run_id
    assert _state(Path(config.checkpoint.dir) / "step-00000006")["run_id"] == first.run_id


@pytest.mark.parametrize("name", ["", ".hidden", "step-00000001", "a/b", "..", "a\\b"])
def test_run_name_must_be_a_plain_directory_name(name: str) -> None:
    with pytest.raises(ConfigError):
        CheckpointConfig(dir="c", run_name=name)


# --- best.json pointer ------------------------------------------------------


def test_best_on_an_already_committed_step_uses_the_pointer(
    tmp_path: Path, tiny_data: SimpleNamespace
) -> None:
    base = _config(
        tmp_path, tiny_data.shard_dir, max_steps=4, dev=str(tiny_data.dev), every=2, keep_last=1
    )
    config = dataclasses.replace(base, eval_every_steps=1000)
    trainer = _scripted([1.5, 1.0, 2.0])(config)
    trainer.fit()  # steps 2 and 4 committed, none of them an eval step
    directory = Path(config.checkpoint.dir)
    committed = _digest(directory / "step-00000004")
    assert trainer.evaluate() == 1.5  # new best on committed step 4: must not raise
    pointer = json.loads((directory / "best.json").read_text(encoding="utf-8"))
    assert pointer == {"step": 4, "metric": 1.5, "run_id": trainer.run_id}
    assert _digest(directory / "step-00000004") == committed  # immutable
    assert trainer.evaluate() == 1.0  # improves again on the same step
    assert json.loads((directory / "best.json").read_text(encoding="utf-8"))["metric"] == 1.0
    assert trainer.evaluate() == 2.0  # worse: pointer unchanged
    assert json.loads((directory / "best.json").read_text(encoding="utf-8"))["metric"] == 1.0
    assert (trainer.best_eval, trainer._best_step) == (1.0, 4)
    assert not [p for p in directory.iterdir() if p.name.startswith(".tmp-best")]


def test_prune_keeps_the_step_named_by_the_pointer(tmp_path: Path) -> None:
    for step in (10, 20, 30):
        _save_small(tmp_path, step)
    checkpoint_module.write_best(tmp_path, 10, 0.5, "r")
    prune_checkpoints(tmp_path, keep_last=1, best_step=None)
    assert [step for step, _ in list_checkpoints(tmp_path)] == [10, 30]
    assert checkpoint_module.read_best(tmp_path) == {"step": 10, "metric": 0.5, "run_id": "r"}
    (tmp_path / "best.json").write_text("garbage", encoding="utf-8")
    assert checkpoint_module.read_best(tmp_path) is None


def test_resume_reads_best_from_the_pointer(tmp_path: Path, tiny_data: SimpleNamespace) -> None:
    base = _config(
        tmp_path, tiny_data.shard_dir, max_steps=4, dev=str(tiny_data.dev), every=2, keep_last=1
    )
    config = base
    trainer = _scripted([0.75])(config)
    trainer.fit()
    trainer.evaluate()  # best at the committed final step, recorded only in best.json
    longer = dataclasses.replace(
        config, optim=dataclasses.replace(config.optim, max_steps=6), allow_recipe_change=True
    )
    resumed = Trainer(longer)
    resumed.fit(resume="auto")
    assert resumed.run_id == trainer.run_id
    assert (resumed.best_eval, resumed._best_step) == (0.75, 4)
