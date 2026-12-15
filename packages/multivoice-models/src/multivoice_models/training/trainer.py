"""Resumable trainer for the multivoice-flow skeleton.

Requires the ``train`` extra (torch). bf16 autocast on CUDA when
supported, fp16 + GradScaler fallback, fp32 on CPU. AdamW with linear
warmup and cosine decay, gradient accumulation and clipping, EMA of
weights, seeded RNGs, and checkpoints every N steps plus on SIGTERM or
KeyboardInterrupt. Metrics go to stdout and a JSONL file; TensorBoard
and matplotlib are optional and imported lazily.

Resume replays the deterministic bucket order from the checkpointed
(epoch, batch cursor) and restores torch/Python RNG states, so an
interrupted run continues bit-for-bit where the hardware is
deterministic. Checkpoints are only taken at optimizer-step boundaries,
so a partially accumulated gradient group is never checkpointed. The
GradScaler growth tracker restarts on resume (its scale is preserved);
this does not affect fp32 CPU runs.
"""

import dataclasses
import json
import logging
import math
import random
import signal
from contextlib import AbstractContextManager
from pathlib import Path
from types import FrameType
from typing import Any, cast

import torch
from torch import Tensor, nn

from multivoice_models.errors import CheckpointError, ConfigError
from multivoice_models.flow.matching import flow_matching_loss, sample_flow
from multivoice_models.flow.model import FlowModel
from multivoice_models.training.checkpoint import (
    latest_checkpoint,
    load_checkpoint,
    prune_checkpoints,
    restore_optimizer,
    restore_rng,
    save_checkpoint,
)
from multivoice_models.training.config import TrainConfig
from multivoice_models.training.data import (
    BucketBatchSampler,
    FlowDataset,
    collate,
    load_manifest,
    load_shards,
)
from multivoice_models.training.vocab import Vocab
from multivoice_text import Frontend

logger = logging.getLogger(__name__)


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
        self.scaler = torch.amp.GradScaler("cuda", enabled=self._fp16)
        self.dataset = self._load_dataset(config.data.train)
        self.dev = self._load_dataset(config.data.dev) if config.data.dev is not None else None
        self.sampler = BucketBatchSampler(
            self.dataset.lengths,
            config.data.batch_size,
            config.seed,
            config.data.shuffle,
        )
        self.step = 0
        self.epoch = 0
        self.batch_cursor = 0
        self.best_eval: float | None = None
        self._best_step: int | None = None
        self._stop = False
        self._tb: Any = None  # optional SummaryWriter; typed Any to keep the import lazy
        self._tb_failed = False
        self._metrics_path = Path(config.checkpoint.dir) / "metrics.jsonl"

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

    def _load_dataset(self, source: str) -> FlowDataset:
        """Load a JSONL manifest or tar shards into a FlowDataset."""
        path = Path(source)
        if path.suffix == ".jsonl":
            utterances = load_manifest(path)
        else:
            cache = (
                Path(self.config.data.cache_dir)
                if self.config.data.cache_dir is not None
                else path.parent / "shard-cache"
            )
            utterances = load_shards(path, cache)
        return FlowDataset(utterances, self.config.model, self.vocab, self.frontend)

    def request_stop(self) -> None:
        """Ask the training loop to stop after the current batch (SIGTERM path)."""
        self._stop = True

    def _handle_sigterm(self, signum: int, frame: FrameType | None) -> None:
        """Signal handler: stop after the current batch, then checkpoint."""
        logger.warning("SIGTERM received; checkpointing after the current batch")
        self._stop = True

    def fit(self, resume: str | None = None) -> None:
        """Train to ``optim.max_steps``, optionally resuming first.

        Args:
            resume: ``auto`` picks the newest checkpoint in the checkpoint
                directory; any other value is a checkpoint step directory.
                None starts a fresh run.

        Raises:
            CheckpointError: If an explicit resume path cannot be read.
        """
        ckpt_dir = Path(self.config.checkpoint.dir)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        if resume is not None:
            path = latest_checkpoint(ckpt_dir) if resume == "auto" else Path(resume)
            if path is not None:
                self._resume(path)
            elif resume != "auto":
                raise CheckpointError(f"no checkpoint at {resume}")
        self._init_tensorboard()
        previous = signal.signal(signal.SIGTERM, self._handle_sigterm)
        try:
            self._train_loop()
        except KeyboardInterrupt:
            logger.warning("interrupted; saving a checkpoint before exit")
        finally:
            signal.signal(signal.SIGTERM, previous)
        self._save()
        if self._tb is not None:
            self._tb.close()

    def _resume(self, path: Path) -> None:
        """Restore model, EMA, optimizer, RNG, and data position."""
        cp = load_checkpoint(path)
        current = json.loads(json.dumps(dataclasses.asdict(self.config.model)))
        if cp.meta["model_config"] != current:
            raise CheckpointError("checkpoint model config differs from the current config")
        if cp.meta["vocab_tokens"] != self.vocab.tokens:
            raise CheckpointError("checkpoint vocabulary differs from the current vocabulary")
        self.model.load_state_dict(cp.model)
        self.ema.load_state_dict(cp.ema)
        restore_optimizer(self.optimizer, cp.optimizer, cp.meta["param_groups"])
        restore_rng(cp.rng, cp.meta["python_rng"])
        self.scaler = torch.amp.GradScaler(
            "cuda",
            enabled=self._fp16,
            init_scale=float(cp.meta["scaler_scale"]),
        )
        self.step = cp.step
        self.epoch = int(cp.meta["epoch"])
        self.batch_cursor = int(cp.meta["batch_cursor"])
        self.best_eval = cp.meta["best_eval"]
        self._best_step = cp.meta["best_step"]
        logger.info(
            "resumed %s at step %d (epoch %d, cursor %d)",
            path,
            self.step,
            self.epoch,
            self.batch_cursor,
        )

    def _train_loop(self) -> None:
        """Run micro-batches, optimizer steps, logging, eval, and checkpoints."""
        cfg = self.config
        accum = cfg.optim.grad_accum
        micro_losses: list[float] = []
        self.model.train()
        while self.step < cfg.optim.max_steps and not self._stop:
            batches = self.sampler.batches(self.epoch)
            while self.batch_cursor < len(batches):
                if self._stop or self.step >= cfg.optim.max_steps:
                    return
                indices = batches[self.batch_cursor]
                samples = [self.dataset[i] for i in indices]
                batch = collate(samples, self.vocab.pad_id).to(self.device)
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
                torch.autograd.backward(self.scaler.scale(loss / accum))
                micro_losses.append(float(loss.detach()))
                self.batch_cursor += 1
                if self.batch_cursor % accum != 0:
                    continue
                grad_norm = self._optimizer_step()
                mean_loss = sum(micro_losses) / len(micro_losses)
                micro_losses.clear()
                if self.step % cfg.log_every_steps == 0:
                    self._log_metrics(mean_loss, grad_norm)
                if self.dev is not None and self.step % cfg.eval_every_steps == 0:
                    self.evaluate()
                if self.step % cfg.checkpoint.every_steps == 0:
                    self._save()
            self.epoch += 1
            self.batch_cursor = 0
            self.optimizer.zero_grad(set_to_none=True)
            micro_losses.clear()

    def _optimizer_step(self) -> float:
        """Clip, schedule, step, and update EMA; return the gradient norm."""
        self.scaler.unscale_(self.optimizer)
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.optim.clip_grad)
        self._set_lr(self.step)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.optimizer.zero_grad(set_to_none=True)
        self.ema.update(self.model)
        self.step += 1
        return float(norm)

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
        with self._metrics_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")

    def evaluate(self) -> float | None:
        """Compute dev loss with EMA weights and save sample mels.

        Returns:
            Mean dev flow-matching loss, or None without a dev set.
        """
        if self.dev is None:
            return None
        self.model.eval()
        saved = {name: p.detach().clone() for name, p in self.model.named_parameters()}
        self.ema.copy_to(self.model)
        losses: list[float] = []
        generator = torch.Generator(device=self.device).manual_seed(self.config.seed + 1)
        sampler = BucketBatchSampler(
            self.dev.lengths,
            self.config.data.batch_size,
            self.config.seed,
            shuffle=False,
        )
        with torch.no_grad():
            for indices in sampler.batches(0):
                samples = [self.dev[i] for i in indices]
                batch = collate(samples, self.vocab.pad_id).to(self.device)
                loss = flow_matching_loss(
                    self.model,
                    batch.mel,
                    batch.frame_lengths,
                    batch.tokens,
                    batch.token_lengths,
                    self.config.model.sigma_min,
                    0.0,
                    generator,
                )
                losses.append(float(loss))
            if self.config.eval_samples > 0:
                self._save_samples(generator)
        with torch.no_grad():
            for name, p in self.model.named_parameters():
                p.copy_(saved[name])
        self.model.train()
        mean = sum(losses) / len(losses)
        if self.best_eval is None or mean < self.best_eval:
            self.best_eval = mean
            self._best_step = self.step
        logger.info("eval step=%d loss=%.4f", self.step, mean)
        self._append_metrics({"step": self.step, "eval_loss": mean})
        if self._tb is not None:
            self._tb.add_scalar("eval/loss", mean, self.step)
        return mean

    def _save_samples(self, generator: torch.Generator) -> None:
        """Sample mels for the first dev items; PNG only if matplotlib exists."""
        if self.dev is None:
            return
        count = min(self.config.eval_samples, len(self.dev))
        samples = [self.dev[i] for i in range(count)]
        batch = collate(samples, self.vocab.pad_id).to(self.device)
        mel = sample_flow(
            self.model,
            batch.tokens,
            batch.token_lengths,
            int(batch.mel.shape[1]),
            self.config.model.nfe,
            self.config.model.cfg_text,
            self.config.model.sampler,
            generator,
        )
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            logger.info("matplotlib is not installed; skipping mel sample PNGs")
            return
        out_dir = Path(self.config.checkpoint.dir) / "samples"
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
        """Write and prune a checkpoint at the current optimizer step."""
        if self.step == 0:
            return
        meta = {
            "epoch": self.epoch,
            "batch_cursor": self.batch_cursor,
            "seed": self.config.seed,
            "best_eval": self.best_eval,
            "best_step": self._best_step,
            "scaler_scale": float(self.scaler.get_scale()),
            "model_config": dataclasses.asdict(self.config.model),
            "vocab_tokens": self.vocab.tokens,
        }
        ckpt_dir = Path(self.config.checkpoint.dir)
        path = save_checkpoint(
            ckpt_dir,
            self.step,
            self.model,
            self.ema.state_dict(),
            self.optimizer,
            meta,
        )
        prune_checkpoints(ckpt_dir, self.config.checkpoint.keep_last, self._best_step)
        logger.info("saved checkpoint %s", path)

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
        log_dir = Path(self.config.checkpoint.dir) / "tensorboard"
        # torch's SummaryWriter is untyped; keep it behind the Any handle.
        writer: Any = SummaryWriter
        self._tb = writer(log_dir=str(log_dir))
