"""TOML training configuration for the multivoice-flow skeleton.

Example (all sections except ``[data]`` and ``[checkpoint]`` are optional)::

    seed = 42
    device = "auto"
    log_every_steps = 10
    eval_every_steps = 50
    eval_samples = 2
    tensorboard = false
    allow_recipe_change = false   # see "Resuming" below

    [model]
    preset = "tiny"          # "tiny" (smoke tests) or "base" (design budget)
    # any FlowConfig field overrides, e.g. dit_layers = 4

    [data]
    train = "shards"         # directory of .tar shards, a glob, or a .jsonl manifest
    dev = "dev.jsonl"        # optional dev manifest/shards for eval
    cache_dir = "shard-cache"
    batch_size = 4
    shuffle = true
    allow_legacy = false     # true only for unindexed / unsplit smoke-test data

    [optim]
    max_steps = 1000
    lr = 0.0001
    min_lr_ratio = 0.1
    warmup_steps = 100
    weight_decay = 0.01
    beta1 = 0.9
    beta2 = 0.95
    grad_accum = 1
    clip_grad = 1.0

    [checkpoint]
    dir = "checkpoints/flow_tg"
    every_steps = 100
    keep_last = 3
    # run_name = "exp2"   # separate namespace; required to start a second run in `dir`

Resuming (``--resume``) restores the sampler seed and checks that the
checkpoint's recipe (seed, batch size, shuffle, gradient accumulation,
schedule inputs, dataset identity) matches this config; a mismatch is an
error. Set ``allow_recipe_change = true`` to continue with the new recipe
on purpose (a changed data order restarts the data position at the start
of the current epoch).

Training precision follows ``model.precision`` (bf16 on CUDA when
supported, fp16 + GradScaler fallback, fp32 on CPU).
"""

import dataclasses
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from multivoice_models._validation import validate_fields
from multivoice_models.errors import ConfigError
from multivoice_models.flow.config import FlowConfig


@dataclass(frozen=True)
class DataConfig:
    """Data sources and batching.

    Attributes:
        train: Training source: shard directory, shard glob, or JSONL manifest.
        dev: Optional dev source for the eval loop.
        cache_dir: Where tar shard members are extracted; None derives a
            ``shard-cache`` directory next to the source.
        batch_size: Samples per micro-batch (bucketed by mel length).
        shuffle: Shuffle batch order each epoch (seeded, reproducible).
        allow_legacy: Also accept shards without ``index.json`` and records
            without a ``split`` field (smoke-test data); pipeline output
            never needs it. Only the ``train`` split feeds ``train`` and only
            ``dev`` feeds ``dev``; ``test`` is never read.
    """

    train: str
    dev: str | None = None
    cache_dir: str | None = None
    batch_size: int = 4
    shuffle: bool = True
    allow_legacy: bool = False

    def __post_init__(self) -> None:
        """Validate the data settings."""
        validate_fields(self)
        if not self.train:
            raise ConfigError("data.train must be a non-empty path")
        if self.batch_size <= 0:
            raise ConfigError("data.batch_size must be positive")


@dataclass(frozen=True)
class OptimConfig:
    """Optimizer and schedule.

    Attributes:
        max_steps: Total optimizer steps (the run stops here).
        lr: Peak learning rate after warmup.
        min_lr_ratio: Cosine floor as a fraction of lr.
        warmup_steps: Linear warmup steps from lr / warmup_steps to lr.
        weight_decay: AdamW weight decay.
        beta1: Adam first-moment decay.
        beta2: Adam second-moment decay.
        grad_accum: Micro-batches per optimizer step.
        clip_grad: Gradient-norm clipping threshold.
    """

    max_steps: int = 1000
    lr: float = 1e-4
    min_lr_ratio: float = 0.1
    warmup_steps: int = 100
    weight_decay: float = 0.01
    beta1: float = 0.9
    beta2: float = 0.95
    grad_accum: int = 1
    clip_grad: float = 1.0

    def __post_init__(self) -> None:
        """Validate the optimizer settings."""
        validate_fields(self)
        if self.max_steps <= 0 or self.grad_accum <= 0:
            raise ConfigError("optim.max_steps and optim.grad_accum must be positive")
        if self.lr <= 0.0 or self.clip_grad <= 0.0:
            raise ConfigError("optim.lr and optim.clip_grad must be positive")
        if self.warmup_steps < 0 or self.warmup_steps >= self.max_steps:
            raise ConfigError("optim.warmup_steps must be in [0, max_steps)")
        if not 0.0 < self.min_lr_ratio <= 1.0:
            raise ConfigError("optim.min_lr_ratio must be in (0, 1]")
        if not 0.0 <= self.beta1 < 1.0 or not 0.0 <= self.beta2 < 1.0:
            raise ConfigError("optim betas must be in [0, 1)")
        if self.weight_decay < 0.0:
            raise ConfigError("optim.weight_decay must not be negative")


@dataclass(frozen=True)
class CheckpointConfig:
    """Checkpoint cadence and retention.

    Attributes:
        dir: Checkpoint directory (Drive/GCS/persistent volume, not ephemeral).
        every_steps: Save every N optimizer steps (also on SIGTERM/interrupt).
        keep_last: Keep the newest N checkpoints plus the best-eval one.
        run_name: Optional namespace: checkpoints, metrics, and samples go to
            ``<dir>/<run_name>``. A fresh run is refused in a directory that
            already holds checkpoints, so a second run in the same ``dir``
            needs its own ``run_name`` (it is also how a resume is forked).
    """

    dir: str
    every_steps: int = 100
    keep_last: int = 3
    run_name: str | None = None

    def __post_init__(self) -> None:
        """Validate the checkpoint settings."""
        validate_fields(self)
        if not self.dir:
            raise ConfigError("checkpoint.dir must be a non-empty path")
        if self.every_steps <= 0 or self.keep_last <= 0:
            raise ConfigError("checkpoint.every_steps and keep_last must be positive")
        name = self.run_name
        if name is not None and (
            not name or name.startswith((".", "step-")) or name != Path(name).name or "\\" in name
        ):
            raise ConfigError(
                "checkpoint.run_name must be a plain directory name "
                "(no separators, not starting with '.' or 'step-')"
            )

    @property
    def path(self) -> Path:
        """Return the directory this run writes to (``dir`` plus the optional run name)."""
        base = Path(self.dir)
        return base / self.run_name if self.run_name is not None else base


@dataclass(frozen=True)
class TrainConfig:
    """Full training run configuration.

    Attributes:
        data: Data sources and batching.
        checkpoint: Checkpoint cadence and retention.
        optim: Optimizer and schedule.
        model: Flow model hyperparameters (precision and EMA decay included).
        seed: Seed for torch, CUDA, and Python RNGs; recorded in checkpoints.
        device: ``auto`` picks CUDA when available, else CPU.
        log_every_steps: Stdout/JSONL metrics cadence.
        eval_every_steps: Dev eval cadence (requires ``data.dev``).
        eval_samples: Sample mels saved per eval (PNG only if matplotlib exists).
        tensorboard: Write TensorBoard event files when tensorboard is installed.
        allow_recipe_change: Permit resuming with a recipe that differs from the
            checkpoint's (otherwise a mismatch is an error).
    """

    data: DataConfig
    checkpoint: CheckpointConfig
    optim: OptimConfig = field(default_factory=OptimConfig)
    model: FlowConfig = field(default_factory=FlowConfig.base)
    seed: int = 42
    device: Literal["auto", "cpu", "cuda"] = "auto"
    log_every_steps: int = 10
    eval_every_steps: int = 100
    eval_samples: int = 2
    tensorboard: bool = False
    allow_recipe_change: bool = False

    def __post_init__(self) -> None:
        """Validate the run settings."""
        validate_fields(self)
        if self.seed < 0:
            raise ConfigError("seed must not be negative")
        if self.log_every_steps <= 0 or self.eval_every_steps <= 0:
            raise ConfigError("log_every_steps and eval_every_steps must be positive")
        if self.eval_samples < 0:
            raise ConfigError("eval_samples must not be negative")


def _check_keys(table: dict[str, Any], known: set[str], section: str) -> None:
    """Reject TOML keys that are not fields of the target config section."""
    unknown = set(table) - known
    if unknown:
        raise ConfigError(f"unknown keys for {section}: {', '.join(sorted(unknown))}")


def _table(raw: dict[str, Any], name: str, *, required: bool = False) -> dict[str, Any]:
    """Return a TOML section as a dict, rejecting scalars and arrays."""
    if name not in raw:
        if required:
            raise ConfigError(f"missing required [{name}] section")
        return {}
    value = raw[name]
    if not isinstance(value, dict):
        raise ConfigError(f"[{name}] must be a table, got {type(value).__name__}")
    return dict(value)


def _build[T](cls: type[T], table: dict[str, Any], section: str, required: tuple[str, ...]) -> T:
    """Construct a section dataclass after checking keys and required fields."""
    _check_keys(table, {f.name for f in dataclasses.fields(cls)}, section)  # type: ignore[arg-type]
    missing = [key for key in required if key not in table]
    if missing:
        raise ConfigError(f"[{section}] is missing required keys: {', '.join(missing)}")
    return cls(**table)


def load_train_config(path: Path) -> TrainConfig:
    """Load and validate a TOML training config.

    Args:
        path: Path to the TOML file.

    Returns:
        The validated run configuration.

    Raises:
        ConfigError: If the file is unreadable or not valid TOML, or on unknown
            keys, malformed sections, an unknown preset, or invalid values
            (wrong types, unknown device/precision/sampler names, non-finite
            numbers).
    """
    try:
        with path.open("rb") as handle:
            raw = tomllib.load(handle)
    except OSError as exc:
        raise ConfigError(f"cannot read config {path}: {exc}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"{path} is not valid TOML: {exc}") from exc
    sections = ("model", "data", "checkpoint", "optim")
    top = {f.name for f in dataclasses.fields(TrainConfig)}
    unknown = set(raw) - top
    if unknown:
        raise ConfigError(f"unknown top-level keys: {', '.join(sorted(unknown))}")
    model_table = _table(raw, "model")
    preset = model_table.pop("preset", "base")
    if preset == "tiny":
        model = FlowConfig.tiny()
    elif preset == "base":
        model = FlowConfig.base()
    else:
        raise ConfigError(f"unknown model preset {preset!r}; expected 'tiny' or 'base'")
    if "family" in model_table:
        raise ConfigError("model.family is fixed to multivoice-flow")
    model_fields = {f.name for f in dataclasses.fields(FlowConfig)}
    _check_keys(model_table, model_fields, "model")
    try:
        model = dataclasses.replace(model, **model_table)
    except TypeError as exc:  # pragma: no cover - guarded by _check_keys
        raise ConfigError(f"invalid [model] section: {exc}") from exc
    rest = {k: v for k, v in raw.items() if k not in sections}
    return TrainConfig(
        data=_build(DataConfig, _table(raw, "data", required=True), "data", ("train",)),
        checkpoint=_build(
            CheckpointConfig, _table(raw, "checkpoint", required=True), "checkpoint", ("dir",)
        ),
        optim=_build(OptimConfig, _table(raw, "optim"), "optim", ()),
        model=model,
        **rest,
    )
