"""Safetensors checkpoints with a JSON sidecar (ADR 0008).

Requires the ``train`` extra (torch, safetensors). No pickle is used
anywhere: model, EMA, optimizer, and RNG states are tensors in
``.safetensors`` files; everything non-tensor (step, data position,
scheduler inputs, scaler scale, Python RNG, configs, vocabulary) lives
in ``state.json``. Optimizer tensors are stored inside the training
checkpoint only; releases export weights alone via ``export_safetensors``.

Layout::

    <dir>/step-00000010/
        model.safetensors      # raw model weights
        ema.safetensors        # EMA weights (used for eval and release)
        optimizer.safetensors  # AdamW moment tensors, keyed "<param idx>.<name>"
        rng.safetensors        # torch CPU (and CUDA) RNG states as uint8
        state.json             # step, epoch, batch cursor, configs, vocab, ...

Writes go to a temporary directory and are renamed atomically, so a
kill mid-save never corrupts the previous checkpoint.
"""

import dataclasses
import json
import os
import random
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file
from torch import Tensor, nn

from multivoice_models.errors import CheckpointError
from multivoice_models.flow.config import FlowConfig
from multivoice_models.flow.model import FlowModel
from multivoice_models.training.vocab import Vocab


@dataclass(frozen=True)
class Checkpoint:
    """Everything read back from one checkpoint directory.

    Attributes:
        step: Optimizer step the checkpoint was taken at.
        model: Model weight tensors.
        ema: EMA weight tensors.
        optimizer: Optimizer moment tensors keyed "<param idx>.<name>".
        rng: Torch RNG states ("cpu", "cuda_0", ...).
        meta: The JSON sidecar (data position, configs, vocab, ...).
    """

    step: int
    model: dict[str, Tensor]
    ema: dict[str, Tensor]
    optimizer: dict[str, Tensor]
    rng: dict[str, Tensor]
    meta: dict[str, Any]


def _step_dir(directory: Path, step: int) -> Path:
    """Return the canonical directory name for a step."""
    return directory / f"step-{step:08d}"


def latest_checkpoint(directory: Path) -> Path | None:
    """Return the newest complete checkpoint directory, or None."""
    best: Path | None = None
    best_step = -1
    if not directory.is_dir():
        return None
    for path in directory.glob("step-*"):
        if not (path / "state.json").is_file():
            continue
        try:
            step = int(path.name.removeprefix("step-"))
        except ValueError:
            continue
        if step > best_step:
            best_step = step
            best = path
    return best


def _cpu(tensors: dict[str, Tensor]) -> dict[str, Tensor]:
    """Copy tensors to contiguous CPU storage for safetensors."""
    return {name: t.detach().cpu().contiguous() for name, t in tensors.items()}


def _optimizer_tensors(optimizer: torch.optim.Optimizer) -> tuple[dict[str, Tensor], list[Any]]:
    """Split optimizer state into tensors and JSON-able param groups."""
    state_dict = optimizer.state_dict()
    tensors: dict[str, Tensor] = {}
    for idx, state in state_dict["state"].items():
        for name, value in state.items():
            if isinstance(value, Tensor):
                tensors[f"{idx}.{name}"] = value.detach().cpu().contiguous()
    groups = [
        {k: v for k, v in group.items() if k != "params"} for group in state_dict["param_groups"]
    ]
    return tensors, groups


def save_checkpoint(
    directory: Path,
    step: int,
    model: nn.Module,
    ema: dict[str, Tensor],
    optimizer: torch.optim.Optimizer,
    meta: dict[str, Any],
) -> Path:
    """Atomically write one checkpoint and return its directory.

    Args:
        directory: Checkpoint root (created if missing).
        step: Current optimizer step.
        model: Model whose weights are saved.
        ema: EMA weight tensors.
        optimizer: Optimizer whose moment tensors are saved.
        meta: Non-tensor state; ``step``, ``param_groups``, and the Python
            RNG state are added here.

    Returns:
        The final ``step-XXXXXXXX`` directory.
    """
    directory.mkdir(parents=True, exist_ok=True)
    tmp = directory / f".tmp-step-{step:08d}-{os.getpid()}"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir()
    save_file(_cpu(dict(model.state_dict())), str(tmp / "model.safetensors"))
    save_file(_cpu(ema), str(tmp / "ema.safetensors"))
    opt_tensors, groups = _optimizer_tensors(optimizer)
    save_file(opt_tensors, str(tmp / "optimizer.safetensors"))
    rng: dict[str, Tensor] = {"cpu": torch.get_rng_state()}
    if torch.cuda.is_available():
        for i, state in enumerate(torch.cuda.get_rng_state_all()):
            rng[f"cuda_{i}"] = state
    save_file(rng, str(tmp / "rng.safetensors"))
    full_meta = {**meta, "step": step, "param_groups": groups, "python_rng": random.getstate()}
    (tmp / "state.json").write_text(json.dumps(full_meta, indent=2), encoding="utf-8")
    final = _step_dir(directory, step)
    if final.exists():
        shutil.rmtree(final)
    os.rename(tmp, final)
    return final


def load_checkpoint(path: Path) -> Checkpoint:
    """Read one checkpoint directory.

    Args:
        path: A ``step-XXXXXXXX`` directory written by ``save_checkpoint``.

    Returns:
        The tensor states and JSON sidecar.

    Raises:
        CheckpointError: If required files are missing or malformed.
    """
    required = ("model.safetensors", "ema.safetensors", "optimizer.safetensors", "rng.safetensors")
    for name in (*required, "state.json"):
        if not (path / name).is_file():
            raise CheckpointError(f"checkpoint {path} is missing {name}")
    try:
        meta = json.loads((path / "state.json").read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise CheckpointError(f"checkpoint {path} has an invalid state.json") from exc
    return Checkpoint(
        step=int(meta["step"]),
        model=load_file(str(path / "model.safetensors")),
        ema=load_file(str(path / "ema.safetensors")),
        optimizer=load_file(str(path / "optimizer.safetensors")),
        rng=load_file(str(path / "rng.safetensors")),
        meta=meta,
    )


def restore_optimizer(
    optimizer: torch.optim.Optimizer,
    tensors: dict[str, Tensor],
    groups: list[Any],
) -> None:
    """Rebuild optimizer state from safetensors tensors and JSON groups."""
    state: dict[int, dict[str, Tensor]] = {}
    for key, tensor in tensors.items():
        idx, name = key.split(".", 1)
        state.setdefault(int(idx), {})[name] = tensor
    current = optimizer.state_dict()
    param_groups = []
    for group, saved in zip(current["param_groups"], groups, strict=True):
        merged = {**group, **saved}
        merged["betas"] = tuple(merged["betas"])
        param_groups.append(merged)
    optimizer.load_state_dict({"state": state, "param_groups": param_groups})


def restore_rng(rng: dict[str, Tensor], python_state: Any) -> None:
    """Restore torch (CPU and CUDA) and Python RNG states."""
    torch.set_rng_state(rng["cpu"])
    if torch.cuda.is_available():
        states = [rng[f"cuda_{i}"] for i in range(torch.cuda.device_count()) if f"cuda_{i}" in rng]
        if len(states) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(states)
    version, internals, gauss = python_state
    random.setstate((version, tuple(internals), gauss))


def prune_checkpoints(directory: Path, keep_last: int, best_step: int | None) -> None:
    """Keep the newest ``keep_last`` checkpoints plus the best-eval one."""
    paths = sorted(directory.glob("step-*"), key=lambda p: p.name)
    keep = set(paths[-keep_last:])
    if best_step is not None:
        best = _step_dir(directory, best_step)
        if best.exists():
            keep.add(best)
    for path in paths:
        if path not in keep and (path / "state.json").is_file():
            shutil.rmtree(path)


def export_safetensors(model: nn.Module, vocab: Vocab, config: FlowConfig, out_dir: Path) -> Path:
    """Export release-style weights: ``model.safetensors`` + ``config.json``.

    Args:
        model: Model to export (pass EMA weights for release).
        vocab: Vocabulary recorded alongside the weights.
        config: Model config recorded alongside the weights.
        out_dir: Output directory (created if missing).

    Returns:
        The output directory.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(_cpu(dict(model.state_dict())), str(out_dir / "model.safetensors"))
    payload = {"model": dataclasses.asdict(config), "vocab": vocab.tokens}
    (out_dir / "config.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_dir


def load_flow_model(path: Path, device: str = "cpu") -> tuple[FlowModel, Vocab]:
    """Rebuild a model from an export directory or a training checkpoint.

    Args:
        path: Directory with ``model.safetensors`` plus ``config.json``
            (export) or ``state.json`` (training checkpoint).
        device: Device to load onto.

    Returns:
        The model in eval mode and its vocabulary.

    Raises:
        CheckpointError: If the directory has no readable config/weights.
    """
    if (path / "config.json").is_file():
        payload = json.loads((path / "config.json").read_text(encoding="utf-8"))
        model_fields = payload["model"]
        tokens = payload["vocab"]
    elif (path / "state.json").is_file():
        meta = json.loads((path / "state.json").read_text(encoding="utf-8"))
        model_fields = meta["model_config"]
        tokens = meta["vocab_tokens"]
    else:
        raise CheckpointError(f"{path} has neither config.json nor state.json")
    prompt = tuple(model_fields["speaker_prompt_seconds"])
    config = FlowConfig(**{**model_fields, "speaker_prompt_seconds": prompt})
    vocab = Vocab(tokens)
    model = FlowModel(config, vocab.size)
    weights = path / "model.safetensors"
    if not weights.is_file():
        raise CheckpointError(f"{path} is missing model.safetensors")
    model.load_state_dict(load_file(str(weights)))
    model.to(device)
    model.eval()
    return model, vocab
