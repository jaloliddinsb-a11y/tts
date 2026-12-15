"""Resumable trainer for the multivoice-flow skeleton.

Requires the ``train`` extra (torch). bf16 autocast on CUDA when
supported, fp16 + GradScaler fallback, fp32 on CPU. AdamW with linear
warmup and cosine decay, gradient accumulation and clipping, EMA of
weights, seeded RNGs, and checkpoints every N steps, on every new best
dev loss, and on a requested stop. Metrics go to stdout and a JSONL
file; TensorBoard and matplotlib are optional and imported lazily.

Consistency rules:

- One optimizer step consumes exactly ``grad_accum`` micro-batches. The
  group counter is independent of the epoch cursor, so accumulation
  carries across epoch boundaries and a short epoch (fewer batches than
  ``grad_accum``) still makes progress.
- State is only ever checkpointed at optimizer-step boundaries, where no
  gradient is pending. SIGTERM and the first SIGINT only request a stop,
  honoured at the next boundary; a second signal raises
  ``KeyboardInterrupt`` immediately, and any exception that escapes the
  loop leaves the last committed checkpoint untouched instead of saving a
  half-updated state.
- A step whose gradients are non-finite (fp16 overflow skipped by the
  GradScaler, or NaN/Inf without one) is skipped: the step counter, EMA,
  and learning-rate schedule do not advance.
- Evaluation swaps in the EMA weights inside ``try``/``finally`` and
  always restores the live weights and the training mode.

Resume replays the deterministic bucket order from the checkpointed
(epoch, batch cursor) and restores torch/Python RNG states, the optimizer,
and the full GradScaler state, so an interrupted run continues
bit-for-bit where the hardware is deterministic. The checkpoint also
records the training recipe (seed, batch size, shuffle, accumulation,
schedule inputs, optimizer hyperparameters, dataset identity); resuming
with a different recipe is an error unless
``TrainConfig.allow_recipe_change`` is set.
"""

import dataclasses
import hashlib
import json
import logging
import math
import random
import signal
import threading
import uuid
from collections.abc import Sequence
from contextlib import AbstractContextManager
from pathlib import Path
from types import FrameType
from typing import Any, cast

import torch
from torch import Tensor, nn

from multivoice_models.errors import CheckpointError, ConfigError
from multivoice_models.flow.matching import (
    flow_matching_loss,
    flow_matching_sums,
    sample_flow,
    solver_steps,
)
from multivoice_models.flow.model import FlowModel
from multivoice_models.training.checkpoint import (
    cleanup_temporary,
    latest_checkpoint,
    list_checkpoints,
    load_checkpoint,
    prune_checkpoints,
    read_best,
    restore_optimizer,
    restore_rng,
    save_checkpoint,
    write_best,
)
from multivoice_models.training.config import TrainConfig
from multivoice_models.training.data import (
    BucketBatchSampler,
    FlowDataset,
    Utterance,
    collate,
    load_manifest,
    load_shards,
)
from multivoice_models.training.vocab import Vocab
from multivoice_text import Frontend

logger = logging.getLogger(__name__)

_MAX_CONSECUTIVE_SKIPS = 50


class EMA:
    """Exponential moving average of model parameters (eval/release weights)."""

    def __init__(self, model: nn.Module, decay: float) -> None:
        """Clone the initial parameters as the shadow weights.

        Args:
            model: Model whose parameters are averaged.
            decay: Per-step decay in (0, 1).

        Raises:
            ConfigError: If decay is outside (0, 1).
        """
        if not 0.0 < decay < 1.0:
            raise ConfigError("ema decay must be in (0, 1)")
        self.decay = decay
        self.shadow = {name: p.detach().clone() for name, p in model.named_parameters()}

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        """Move the shadow weights one step toward the current parameters."""
        for name, p in model.named_parameters():
            self.shadow[name].lerp_(p.detach(), 1.0 - self.decay)

    def state_dict(self) -> dict[str, Tensor]:
        """Return the shadow tensors (for checkpointing)."""
        return self.shadow

    def load_state_dict(self, state: dict[str, Tensor]) -> None:
        """Restore shadow tensors from a checkpoint.

        Args:
            state: Shadow tensors keyed by parameter name.

        Raises:
            CheckpointError: If the parameter names do not match.
        """
        if set(state) != set(self.shadow):
            raise CheckpointError("EMA state does not match the model parameters")
        for name, tensor in state.items():
            self.shadow[name].copy_(tensor)

    @torch.no_grad()
    def copy_to(self, model: nn.Module) -> None:
        """Copy the shadow weights into a model (for eval/export)."""
        for name, p in model.named_parameters():
            p.copy_(self.shadow[name])


@dataclasses.dataclass(frozen=True)
class StepOutcome:
    """Result of one optimizer-step attempt.

    Attributes:
        grad_norm: Pre-clip global gradient norm (may be non-finite when skipped).
        applied: Whether the parameters were updated. A skipped step does not
            advance the step counter, the EMA, or the learning-rate schedule.
    """

    grad_norm: float
    applied: bool


class Trainer:
    """Trains a FlowModel with checkpointing, EMA, and periodic dev eval."""

    def __init__(self, config: TrainConfig) -> None:
        """Build model, optimizer, data, and run state from a config.

        Args:
            config: The validated run configuration.

        Raises:
            ConfigError: If ``device='cuda'`` but CUDA is unavailable.
        """
        self.config = config
        self.device = self._resolve_device(config.device)
        logger.info("training on %s (torch %s)", self.device, torch.__version__)
        torch.manual_seed(config.seed)
        random.seed(config.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(config.seed)
        self.vocab = Vocab.for_language(config.model.language)
        self.frontend = Frontend(config.model.language)
        self.model = FlowModel(config.model, self.vocab.size).to(self.device)
        self.ema = EMA(self.model, config.model.ema_decay)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=config.optim.lr,
            betas=(config.optim.beta1, config.optim.beta2),
            weight_decay=config.optim.weight_decay,
        )
        self._amp_dtype = self._resolve_amp_dtype(config.model.precision)
        self._fp16 = self._amp_dtype is torch.float16
        self.scaler = self._make_scaler()
        self.dataset = self._load_dataset(config.data.train, ("train",))
        self.dev = (
            self._load_dataset(config.data.dev, ("dev",)) if config.data.dev is not None else None
        )
        self.sampler = BucketBatchSampler(
            self.dataset.lengths,
            config.data.batch_size,
            config.seed,
            config.data.shuffle,
        )
        self.step = 0
        self.epoch = 0
        self.batch_cursor = 0
        self.skipped_steps = 0
        self.run_id = uuid.uuid4().hex
        self.parent_run_id: str | None = None
        self.best_eval: float | None = None
        self._best_step: int | None = None
        self._stop = False
        self._signals_seen = 0
        self._consecutive_skips = 0
        self._epoch_batches: tuple[int, list[list[int]]] | None = None
        self._tb: Any = None  # optional SummaryWriter; typed Any to keep the import lazy
        self._tb_failed = False
        self._metrics_path = config.checkpoint.path / "metrics.jsonl"

    @staticmethod
    def _resolve_device(choice: str) -> torch.device:
        """Resolve auto/cpu/cuda into a torch device."""
        if choice == "cpu":
            return torch.device("cpu")
        if choice == "cuda":
            if not torch.cuda.is_available():
                raise ConfigError("device='cuda' but CUDA is not available")
            return torch.device("cuda")
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _resolve_amp_dtype(self, precision: str) -> torch.dtype | None:
        """Pick the autocast dtype: bf16/fp16 on CUDA, fp32 (None) on CPU."""
        if self.device.type != "cuda" or precision == "fp32":
            return None
        if precision == "bf16" and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16

    def _make_scaler(self) -> torch.amp.GradScaler:
        """Create the loss scaler: active for fp16 on CUDA, a no-op otherwise."""
        return torch.amp.GradScaler("cuda", enabled=self._fp16)

    def _load_dataset(self, source: str, splits: tuple[str, ...]) -> FlowDataset:
        """Load the given splits of a JSONL manifest or tar shards into a FlowDataset.

        ``data.allow_legacy`` additionally accepts unindexed shards and records
        without a ``split`` (smoke-test data); the held-out ``test`` split is
        never loaded.
        """
        path = Path(source)
        legacy = self.config.data.allow_legacy
        if path.suffix == ".jsonl":
            utterances: Sequence[Utterance] = load_manifest(
                path, splits=splits, allow_unsplit=legacy
            )
        else:
            cache = (
                Path(self.config.data.cache_dir)
                if self.config.data.cache_dir is not None
                else path.parent / "shard-cache"
            )
            utterances = load_shards(
                path, cache, splits=splits, allow_unsplit=legacy, allow_unindexed=legacy
            )
        return FlowDataset(utterances, self.config.model, self.vocab, self.frontend)

    def request_stop(self) -> None:
        """Ask the loop to stop at the next optimizer-step boundary, then checkpoint."""
        self._stop = True

    def _handle_signal(self, signum: int, frame: FrameType | None) -> None:
        """Defer the first SIGTERM/SIGINT to a step boundary; escalate on the second."""
        self._signals_seen += 1
        if self._signals_seen > 1:
            logger.warning("second signal %d; aborting without a checkpoint", signum)
            raise KeyboardInterrupt
        logger.warning("signal %d received; stopping after the current optimizer step", signum)
        self._stop = True

    def _install_signal_handlers(self) -> dict[int, Any]:
        """Install the deferred-stop handlers (main thread only); return the old ones."""
        if threading.current_thread() is not threading.main_thread():
            return {}
        return {
            signum: signal.signal(signum, self._handle_signal)
            for signum in (signal.SIGTERM, signal.SIGINT)
        }

    def fit(self, resume: str | None = None) -> None:
        """Train to ``optim.max_steps``, optionally resuming first.

        A normal return (finished or stopped at a step boundary) commits a
        final checkpoint. Any exception, including ``KeyboardInterrupt``,
        propagates without saving: the loop may have been interrupted
        mid-update, so the last committed checkpoint is kept as is.

        Args:
            resume: ``auto`` picks the newest complete checkpoint in the
                checkpoint directory; any other value is a checkpoint step
                directory. None starts a fresh run.

        Raises:
            CheckpointError: If an explicit resume path cannot be read, or the
                checkpoint's recipe differs and ``allow_recipe_change`` is off.
        """
        ckpt_dir = self.config.checkpoint.path
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        cleanup_temporary(ckpt_dir)
        existing = list_checkpoints(ckpt_dir)
        path = None
        if resume is not None:
            path = latest_checkpoint(ckpt_dir) if resume == "auto" else Path(resume)
            if path is None and resume != "auto":
                raise CheckpointError(f"no checkpoint at {resume}")
        if path is not None:
            self._check_resume_namespace(path, ckpt_dir, existing)
            self._resume(path, fork=path.parent.resolve() != ckpt_dir.resolve())
        elif existing:
            raise CheckpointError(
                f"{ckpt_dir} already holds checkpoints (latest step {existing[-1][0]}); a new "
                "run would collide with them. Resume (--resume auto), or set "
                "checkpoint.run_name to start the run in its own namespace."
            )
        self._init_tensorboard()
        self._signals_seen = 0
        previous = self._install_signal_handlers()
        try:
            self._train_loop()
        except BaseException:
            logger.warning("training aborted; the last committed checkpoint is kept as is")
            raise
        finally:
            for signum, handler in previous.items():
                signal.signal(signum, handler)
            if self._tb is not None:
                self._tb.close()
                self._tb = None
        self._save()

    @staticmethod
    def _check_resume_namespace(
        path: Path, ckpt_dir: Path, existing: list[tuple[int, Path]]
    ) -> None:
        """Refuse rollbacks inside a namespace and forks into a used one."""
        if path.parent.resolve() == ckpt_dir.resolve():
            if existing and path.resolve() != existing[-1][1].resolve():
                raise CheckpointError(
                    f"{path} is not the newest checkpoint in {ckpt_dir} (step "
                    f"{existing[-1][0]} exists); resuming it would overwrite that history. "
                    "Resume the newest one, or fork by setting checkpoint.run_name to a "
                    "new namespace."
                )
        elif existing:
            raise CheckpointError(
                f"cannot fork {path} into {ckpt_dir}: it already holds checkpoints; "
                "choose an unused checkpoint.run_name"
            )

    def _dataset_identity(self) -> dict[str, Any]:
        """Describe the training data: pipeline fingerprint, size, and length digest."""
        digest = hashlib.sha256(",".join(map(str, self.dataset.lengths)).encode()).hexdigest()
        return {
            "fingerprint": getattr(self.dataset, "fingerprint", None),
            "size": len(self.dataset),
            "lengths_sha256": digest,
        }

    def _recipe(self) -> dict[str, Any]:
        """Return every input that fixes the meaning of the saved data position and schedule."""
        cfg = self.config
        return {
            "seed": cfg.seed,
            "batch_size": cfg.data.batch_size,
            "shuffle": cfg.data.shuffle,
            "grad_accum": cfg.optim.grad_accum,
            "schedule": {
                "lr": cfg.optim.lr,
                "min_lr_ratio": cfg.optim.min_lr_ratio,
                "warmup_steps": cfg.optim.warmup_steps,
                "max_steps": cfg.optim.max_steps,
            },
            "optimizer": {
                "beta1": cfg.optim.beta1,
                "beta2": cfg.optim.beta2,
                "weight_decay": cfg.optim.weight_decay,
                "clip_grad": cfg.optim.clip_grad,
            },
            "dataset": self._dataset_identity(),
        }

    @staticmethod
    def _flatten(prefix: str, value: Any, out: dict[str, Any]) -> dict[str, Any]:
        """Flatten nested dicts into dotted keys."""
        if isinstance(value, dict):
            for key, item in value.items():
                Trainer._flatten(f"{prefix}.{key}" if prefix else str(key), item, out)
        else:
            out[prefix] = value
        return out

    def _recipe_differences(self, saved: dict[str, Any]) -> list[str]:
        """List the recipe fields whose saved value differs from the current config."""
        old = self._flatten("", saved, {})
        new = self._flatten("", self._recipe(), {})
        return [
            f"{key}: checkpoint={old.get(key)!r}, config={new.get(key)!r}"
            for key in sorted(old.keys() | new.keys())
            if old.get(key) != new.get(key)
        ]

    def _resume(self, path: Path, fork: bool = False) -> None:
        """Restore model, EMA, optimizer, scaler, RNG, and data position.

        A plain resume continues the checkpoint's run (same ``run_id``). A fork
        (the checkpoint lives in another namespace) starts a new run that
        records the source run as its parent.
        """
        cp = load_checkpoint(path)
        current = json.loads(json.dumps(dataclasses.asdict(self.config.model)))
        if cp.meta["model_config"] != current:
            raise CheckpointError("checkpoint model config differs from the current config")
        if cp.meta["vocab_tokens"] != self.vocab.tokens:
            raise CheckpointError("checkpoint vocabulary differs from the current vocabulary")
        differences = self._recipe_differences(cp.meta["recipe"])
        order_keys = ("seed", "batch_size", "shuffle", "dataset")
        reorder = any(d.startswith(order_keys) for d in differences)
        if differences:
            if not self.config.allow_recipe_change:
                raise CheckpointError(
                    f"checkpoint {path} was trained with a different recipe "
                    "(set allow_recipe_change = true to continue on purpose): "
                    + "; ".join(differences)
                )
            logger.warning("resuming with a changed recipe: %s", "; ".join(differences))
        self.model.load_state_dict(cp.model)
        self.ema.load_state_dict(cp.ema)
        restore_optimizer(self.optimizer, cp.optimizer, cp.meta["param_groups"])
        self._apply_optimizer_hyperparameters()
        restore_rng(cp.rng, cp.meta["python_rng"])
        self.scaler = self._make_scaler()
        if self.scaler.is_enabled() and cp.meta["scaler"]:
            self.scaler.load_state_dict(cp.meta["scaler"])
        self.step = cp.step
        self.epoch = int(cp.meta["epoch"])
        self.batch_cursor = 0 if reorder else int(cp.meta["batch_cursor"])
        self.skipped_steps = int(cp.meta["skipped_steps"])
        if fork:
            self.parent_run_id = cp.meta["run_id"]
        else:
            self.run_id = cp.meta["run_id"]
            self.parent_run_id = cp.meta.get("parent_run_id")
        self.best_eval = cp.meta["best_eval"]
        self._best_step = cp.meta["best_step"]
        pointer = read_best(path.parent)
        if pointer and pointer["run_id"] == cp.meta["run_id"] and pointer["step"] <= cp.step:
            self.best_eval, self._best_step = pointer["metric"], pointer["step"]
        logger.info(
            "resumed %s at step %d (epoch %d, cursor %d)",
            path,
            self.step,
            self.epoch,
            self.batch_cursor,
        )

    def _apply_optimizer_hyperparameters(self) -> None:
        """Re-apply the configured Adam hyperparameters after restoring saved groups."""
        optim = self.config.optim
        for group in self.optimizer.param_groups:
            group["betas"] = (optim.beta1, optim.beta2)
            group["weight_decay"] = optim.weight_decay

    def _batches_for(self, epoch: int) -> list[list[int]]:
        """Return the (cached) deterministic batch list of an epoch."""
        if self._epoch_batches is None or self._epoch_batches[0] != epoch:
            self._epoch_batches = (epoch, self.sampler.batches(epoch))
        return self._epoch_batches[1]

    def _next_indices(self) -> list[int]:
        """Return the next micro-batch's dataset indices and advance the data position.

        The position stays canonical: when an epoch is exhausted it rolls over
        to ``(epoch + 1, 0)`` immediately, whether or not an optimizer step
        ends there.
        """
        batches = self._batches_for(self.epoch)
        indices = batches[self.batch_cursor]
        self.batch_cursor += 1
        if self.batch_cursor >= len(batches):
            self.epoch += 1
            self.batch_cursor = 0
        return indices

    def _micro_batch(self, weight: float) -> float:
        """Run forward and backward on the next micro-batch; return its unscaled loss."""
        indices = self._next_indices()
        samples = [self.dataset[i] for i in indices]
        batch = collate(samples, self.vocab.pad_id).to(self.device)
        cfg = self.config
        # torch's autocast.__enter__ is unannotated; use it through the
        # typed context-manager protocol.
        amp_ctx = cast(
            AbstractContextManager[Any],
            torch.amp.autocast(
                device_type=self.device.type,
                dtype=self._amp_dtype if self._amp_dtype is not None else torch.float32,
                enabled=self._amp_dtype is not None,
            ),
        )
        with amp_ctx:
            loss = flow_matching_loss(
                self.model,
                batch.mel,
                batch.frame_lengths,
                batch.tokens,
                batch.token_lengths,
                cfg.model.sigma_min,
                cfg.model.text_cfg_dropout,
            )
        torch.autograd.backward(self.scaler.scale(loss * weight))
        return float(loss.detach())

    def _train_loop(self) -> None:
        """Run accumulation groups, optimizer steps, logging, eval, and checkpoints."""
        cfg = self.config
        accum = cfg.optim.grad_accum
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        while self.step < cfg.optim.max_steps and not self._stop:
            micro_losses = [self._micro_batch(1.0 / accum) for _ in range(accum)]
            outcome = self._optimizer_step()
            if not outcome.applied:
                continue
            mean_loss = sum(micro_losses) / len(micro_losses)
            if self.step % cfg.log_every_steps == 0:
                self._log_metrics(mean_loss, outcome.grad_norm)
            if self.dev is not None and self.step % cfg.eval_every_steps == 0:
                self.evaluate()
            if self.step % cfg.checkpoint.every_steps == 0:
                self._save()

    def _optimizer_step(self) -> StepOutcome:
        """Clip, schedule, step, and update EMA unless the gradients are non-finite.

        Returns:
            The gradient norm and whether the update was applied. On a skip the
            step counter, EMA, and schedule stay where they were, so the same
            learning rate is used for the retry.

        Raises:
            FloatingPointError: After too many consecutive skipped steps.
        """
        scaler = self.scaler
        scale_before = scaler.get_scale() if scaler.is_enabled() else None
        scaler.unscale_(self.optimizer)
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.optim.clip_grad)
        self._set_lr(self.step)
        if scale_before is not None:
            # The scaler skips optimizer.step() on non-finite gradients and lowers
            # its scale, which is how an overflow is told apart from a growth.
            scaler.step(self.optimizer)
            scaler.update()
            applied = scaler.get_scale() >= scale_before
        elif bool(torch.isfinite(norm)):
            self.optimizer.step()
            applied = True
        else:
            applied = False
        self.optimizer.zero_grad(set_to_none=True)
        if not applied:
            self.skipped_steps += 1
            self._consecutive_skips += 1
            logger.warning(
                "non-finite gradients at step %d; update skipped (%d skipped in total)",
                self.step,
                self.skipped_steps,
            )
            if self._consecutive_skips >= _MAX_CONSECUTIVE_SKIPS:
                raise FloatingPointError(
                    f"{_MAX_CONSECUTIVE_SKIPS} consecutive optimizer steps had non-finite gradients"
                )
            return StepOutcome(float(norm), False)
        self._consecutive_skips = 0
        self.ema.update(self.model)
        self.step += 1
        return StepOutcome(float(norm), True)

    def _lr_at(self, step: int) -> float:
        """Linear warmup then cosine decay to ``lr * min_lr_ratio``."""
        optim = self.config.optim
        if step < optim.warmup_steps:
            return optim.lr * (step + 1) / optim.warmup_steps
        progress = (step - optim.warmup_steps) / max(optim.max_steps - optim.warmup_steps, 1)
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))
        return optim.lr * (optim.min_lr_ratio + (1.0 - optim.min_lr_ratio) * cosine)

    def _set_lr(self, step: int) -> None:
        """Apply the schedule to every optimizer param group."""
        lr = self._lr_at(step)
        for group in self.optimizer.param_groups:
            group["lr"] = lr

    def _log_metrics(self, loss: float, grad_norm: float) -> None:
        """Write one metrics record to stdout, JSONL, and optionally TensorBoard."""
        lr = self._lr_at(self.step - 1)
        record = {"step": self.step, "loss": loss, "lr": lr, "grad_norm": grad_norm}
        logger.info("step=%d loss=%.4f lr=%.3e grad_norm=%.3f", self.step, loss, lr, grad_norm)
        self._append_metrics(record)
        if self._tb is not None:
            self._tb.add_scalar("train/loss", loss, self.step)
            self._tb.add_scalar("train/lr", lr, self.step)

    def _append_metrics(self, record: dict[str, Any]) -> None:
        """Append one JSON record to the metrics JSONL file."""
        self._metrics_path.parent.mkdir(parents=True, exist_ok=True)
        with self._metrics_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")

    def evaluate(self) -> float | None:
        """Compute dev loss with EMA weights, save sample mels, and track the best.

        The dev loss is the total squared error over the total number of valid
        mel elements, so every element weighs the same whatever the batch
        sizes. A new best is committed as a checkpoint right away.

        Returns:
            Dev flow-matching loss, or None without a dev set.
        """
        if self.dev is None:
            return None
        mean = self._dev_loss(self.dev)
        logger.info("eval step=%d loss=%.4f", self.step, mean)
        self._append_metrics({"step": self.step, "eval_loss": mean})
        if self._tb is not None:
            self._tb.add_scalar("eval/loss", mean, self.step)
        if self.best_eval is None or mean < self.best_eval:
            if self.step > 0:
                self._record_best(mean)
            else:
                self.best_eval = mean
        return mean

    def _record_best(self, mean: float) -> None:
        """Commit the current step (a no-op if this run already did), then point best.json at it.

        The committed step's ``state.json`` is never rewritten; the pointer is
        replaced atomically afterwards, and the in-memory record and pruning
        follow only once it is on disk, so the previous best survives any
        failure along the way.
        """
        ckpt_dir = self.config.checkpoint.path
        self._save()
        write_best(ckpt_dir, self.step, mean, self.run_id)
        self.best_eval, self._best_step = mean, self.step
        prune_checkpoints(ckpt_dir, self.config.checkpoint.keep_last, self._best_step)

    def _dev_loss(self, dev: FlowDataset) -> float:
        """Run the dev pass under EMA weights, restoring live weights and mode afterwards."""
        was_training = self.model.training
        live = {name: p.detach().clone() for name, p in self.model.named_parameters()}
        try:
            self.model.eval()
            self.ema.copy_to(self.model)
            generator = torch.Generator(device=self.device).manual_seed(self.config.seed + 1)
            sampler = BucketBatchSampler(
                dev.lengths,
                self.config.data.batch_size,
                self.config.seed,
                shuffle=False,
            )
            total = torch.zeros((), dtype=torch.float64)
            count = torch.zeros((), dtype=torch.float64)
            with torch.no_grad():
                for indices in sampler.batches(0):
                    samples = [dev[i] for i in indices]
                    batch = collate(samples, self.vocab.pad_id).to(self.device)
                    squared, elements = flow_matching_sums(
                        self.model,
                        batch.mel,
                        batch.frame_lengths,
                        batch.tokens,
                        batch.token_lengths,
                        self.config.model.sigma_min,
                        0.0,
                        generator,
                    )
                    total += float(squared)
                    count += float(elements)
                if self.config.eval_samples > 0:
                    self._save_samples(generator)
        finally:
            with torch.no_grad():
                for name, p in self.model.named_parameters():
                    p.copy_(live[name])
            self.model.train(was_training)
        return float(total / count.clamp(min=1.0))

    def _save_samples(self, generator: torch.Generator) -> None:
        """Sample mels for the first dev items; PNG only if matplotlib exists."""
        if self.dev is None:
            return
        count = min(self.config.eval_samples, len(self.dev))
        samples = [self.dev[i] for i in range(count)]
        batch = collate(samples, self.vocab.pad_id).to(self.device)
        model_cfg = self.config.model
        mel = sample_flow(
            self.model,
            batch.tokens,
            batch.token_lengths,
            int(batch.mel.shape[1]),
            solver_steps(model_cfg.nfe, model_cfg.sampler),
            model_cfg.cfg_text,
            model_cfg.sampler,
            generator,
            frame_lengths=batch.frame_lengths,
        )
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            logger.info("matplotlib is not installed; skipping mel sample PNGs")
            return
        out_dir = self.config.checkpoint.path / "samples"
        out_dir.mkdir(parents=True, exist_ok=True)
        for i in range(count):
            frames = int(batch.frame_lengths[i])
            image = mel[i, :frames].transpose(0, 1).cpu().numpy()
            fig, ax = plt.subplots()
            ax.imshow(image, origin="lower", aspect="auto")
            ax.set_xlabel("frame")
            ax.set_ylabel("mel bin")
            fig.savefig(out_dir / f"step-{self.step:08d}-{i}.png")
            plt.close(fig)

    def _save(self) -> None:
        """Commit a checkpoint at the current optimizer step, then prune.

        Committed step directories are immutable, so saving a step that is
        already on disk changes nothing. ``best_eval``/``best_step`` in
        ``state.json`` are informational; ``best.json`` is authoritative.
        """
        if self.step == 0:
            return
        meta = {
            "run_id": self.run_id,
            "parent_run_id": self.parent_run_id,
            "epoch": self.epoch,
            "batch_cursor": self.batch_cursor,
            "seed": self.config.seed,
            "best_eval": self.best_eval,
            "best_step": self._best_step,
            "skipped_steps": self.skipped_steps,
            "scaler": self.scaler.state_dict(),
            "recipe": self._recipe(),
            "model_config": dataclasses.asdict(self.config.model),
            "vocab_tokens": self.vocab.tokens,
        }
        ckpt_dir = self.config.checkpoint.path
        path = save_checkpoint(
            ckpt_dir,
            self.step,
            self.model,
            self.ema.state_dict(),
            self.optimizer,
            meta,
        )
        prune_checkpoints(ckpt_dir, self.config.checkpoint.keep_last, self._best_step)
        logger.info("checkpoint %s", path)

    def _init_tensorboard(self) -> None:
        """Create a SummaryWriter if enabled and tensorboard is installed."""
        if not self.config.tensorboard or self._tb is not None or self._tb_failed:
            return
        try:
            from torch.utils.tensorboard import SummaryWriter
        except ImportError:
            logger.warning("tensorboard is not installed; continuing without it")
            self._tb_failed = True
            return
        log_dir = self.config.checkpoint.path / "tensorboard"
        # torch's SummaryWriter is untyped; keep it behind the Any handle.
        writer: Any = SummaryWriter
        self._tb = writer(log_dir=str(log_dir))
