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

Commit protocol. A checkpoint is written into a hidden temporary
directory, every file is fsynced, and the directory is renamed to its
final ``step-XXXXXXXX`` name in one atomic step. Committed step
directories are immutable: saving a step that is already committed is a
no-op, so a kill can never destroy a checkpoint that was once valid.
``state.json`` records the byte size of every other file; discovery
(``latest_checkpoint``, ``list_checkpoints``) accepts only directories
whose files all exist with the recorded sizes, so a truncated or
half-copied directory is never resumed from. Pruning touches only
complete directories that match the canonical name and never deletes
anything else in the checkpoint directory.
"""

import dataclasses
import json
import os
import random
import re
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


_STEP_RE = re.compile(r"^step-(\d{8,})$")
_TENSOR_FILES = (
    "model.safetensors",
    "ema.safetensors",
    "optimizer.safetensors",
    "rng.safetensors",
)
_STATE_FILE = "state.json"


def _step_dir(directory: Path, step: int) -> Path:
    """Return the canonical directory name for a step."""
    return directory / f"step-{step:08d}"


def _parse_step(path: Path) -> int | None:
    """Return the step encoded in a canonical checkpoint directory name."""
    match = _STEP_RE.match(path.name)
    if match is None or not path.is_dir() or path.is_symlink():
        return None
    step = int(match.group(1))
    return step if _step_dir(path.parent, step).name == path.name else None


def is_complete(path: Path) -> bool:
    """Return whether a directory is a fully committed checkpoint.

    Complete means: canonical name, parseable ``state.json`` whose step
    matches the name, and every recorded file present with its recorded size.
    """
    step = _parse_step(path)
    if step is None:
        return False
    try:
        meta = json.loads((path / _STATE_FILE).read_text(encoding="utf-8"))
        sizes = meta["files"]
        if int(meta["step"]) != step or set(sizes) != set(_TENSOR_FILES):
            return False
        return all((path / n).is_file() and (path / n).stat().st_size == sizes[n] for n in sizes)
    except (OSError, ValueError, KeyError, TypeError):
        return False


def list_checkpoints(directory: Path) -> list[tuple[int, Path]]:
    """Return ``(step, path)`` of every complete checkpoint, oldest first."""
    if not directory.is_dir():
        return []
    found = []
    for path in directory.iterdir():
        step = _parse_step(path)
        if step is not None and is_complete(path):
            found.append((step, path))
    return sorted(found)


def latest_checkpoint(directory: Path) -> Path | None:
    """Return the newest complete checkpoint directory, or None."""
    found = list_checkpoints(directory)
    return found[-1][1] if found else None


def cleanup_temporary(directory: Path) -> None:
    """Remove leftover temporary and half-deleted directories of this module.

    Only names this module creates (``.tmp-step-*`` and ``.deleting-step-*``)
    are touched. Call it when no other writer uses the directory.
    """
    if not directory.is_dir():
        return
    for path in directory.iterdir():
        if path.is_dir() and path.name.startswith((".tmp-step-", ".deleting-step-")):
            shutil.rmtree(path, ignore_errors=True)


def _fsync_file(path: Path) -> None:
    """Flush one file's contents to stable storage."""
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _fsync_dir(path: Path) -> None:
    """Flush a directory entry table to stable storage (best effort on Windows)."""
    if os.name == "nt":  # pragma: no cover - directories cannot be opened on Windows
        return
    _fsync_file(path)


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


_IDENTITY_KEYS = (
    "run_id",
    "epoch",
    "batch_cursor",
    "skipped_steps",
    "scaler",
    "recipe",
)


_BEST_FILE = "best.json"


def write_best(directory: Path, step: int, metric: float, run_id: str | None) -> None:
    """Atomically record which committed step holds the best dev loss.

    The pointer lives next to the step directories, so the immutable
    ``state.json`` of a committed step never has to change when a later
    evaluation of the same step improves on the previous best.
    """
    directory.mkdir(parents=True, exist_ok=True)
    tmp = directory / f".tmp-best-{os.getpid()}.json"
    tmp.write_text(json.dumps({"step": step, "metric": metric, "run_id": run_id}), encoding="utf-8")
    _fsync_file(tmp)
    os.replace(tmp, directory / _BEST_FILE)
    _fsync_dir(directory)


def read_best(directory: Path) -> dict[str, Any] | None:
    """Return the best-eval pointer (step, metric, run_id), or None if absent or invalid."""
    try:
        data = json.loads((directory / _BEST_FILE).read_text(encoding="utf-8"))
        return {
            "step": int(data["step"]),
            "metric": float(data["metric"]),
            "run_id": data.get("run_id"),
        }
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _require_same_state(existing: Path, meta: dict[str, Any]) -> None:
    """Allow skipping a save only if the committed step is this run's identical state.

    Raises:
        CheckpointError: If the committed directory belongs to another run or
            records a different state for the same step.
    """
    saved = json.loads((existing / _STATE_FILE).read_text(encoding="utf-8"))
    differing = [
        key for key in _IDENTITY_KEYS if json.loads(json.dumps(meta.get(key))) != saved.get(key)
    ]
    if differing:
        raise CheckpointError(
            f"{existing} is already committed by "
            + ("a different run" if "run_id" in differing else "this run with a different state")
            + f" (differs in: {', '.join(differing)}); committed checkpoints are never replaced"
        )


def save_checkpoint(
    directory: Path,
    step: int,
    model: nn.Module,
    ema: dict[str, Tensor],
    optimizer: torch.optim.Optimizer,
    meta: dict[str, Any],
) -> Path:
    """Atomically commit one checkpoint and return its directory.

    A step that is already committed (complete) is never rewritten. It is
    returned unchanged only when it belongs to the same run (``meta["run_id"]``)
    and records the same state; anything else is an error.

    Args:
        directory: Checkpoint root (created if missing).
        step: Current optimizer step.
        model: Model whose weights are saved.
        ema: EMA weight tensors.
        optimizer: Optimizer whose moment tensors are saved.
        meta: Non-tensor state; ``step``, ``param_groups``, ``files``, and
            the Python RNG state are added here.

    Returns:
        The final ``step-XXXXXXXX`` directory.

    Raises:
        CheckpointError: If the final name is taken by something that is not
            a complete checkpoint, or by a checkpoint of another run or state
            (it is never overwritten or deleted).
    """
    directory.mkdir(parents=True, exist_ok=True)
    final = _step_dir(directory, step)
    if is_complete(final):
        _require_same_state(final, meta)
        return final
    if final.exists() or final.is_symlink():
        raise CheckpointError(f"{final} exists but is not a complete checkpoint; refusing to touch")
    tmp = directory / f".tmp-step-{step:08d}-{os.getpid()}"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir()
    try:
        save_file(_cpu(dict(model.state_dict())), str(tmp / "model.safetensors"))
        save_file(_cpu(ema), str(tmp / "ema.safetensors"))
        opt_tensors, groups = _optimizer_tensors(optimizer)
        save_file(opt_tensors, str(tmp / "optimizer.safetensors"))
        rng: dict[str, Tensor] = {"cpu": torch.get_rng_state()}
        if torch.cuda.is_available():
            for i, state in enumerate(torch.cuda.get_rng_state_all()):
                rng[f"cuda_{i}"] = state
        save_file(rng, str(tmp / "rng.safetensors"))
        sizes = {name: (tmp / name).stat().st_size for name in _TENSOR_FILES}
        full_meta = {
            **meta,
            "step": step,
            "param_groups": groups,
            "python_rng": random.getstate(),
            "files": sizes,
        }
        (tmp / _STATE_FILE).write_text(json.dumps(full_meta, indent=2), encoding="utf-8")
        for name in (*_TENSOR_FILES, _STATE_FILE):
            _fsync_file(tmp / name)
        _fsync_dir(tmp)
        os.rename(tmp, final)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    _fsync_dir(directory)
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
    for name in (*_TENSOR_FILES, _STATE_FILE):
        if not (path / name).is_file():
            raise CheckpointError(f"checkpoint {path} is missing {name}")
    try:
        meta = json.loads((path / _STATE_FILE).read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise CheckpointError(f"checkpoint {path} has an invalid state.json") from exc
    if not is_complete(path):
        raise CheckpointError(f"checkpoint {path} is incomplete or corrupt (size mismatch)")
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


def prune_checkpoints(directory: Path, keep_last: int, best_step: int | None) -> list[Path]:
    """Delete old checkpoints, keeping the newest ``keep_last`` and the best.

    Only complete, canonically named checkpoint directories are candidates;
    incomplete or foreign entries are left alone. Each victim is first
    renamed out of the ``step-*`` namespace (atomic), so an interrupted
    deletion never leaves a half-removed directory that looks recognizable.

    Args:
        directory: Checkpoint root.
        keep_last: Number of newest complete checkpoints to keep.
        best_step: Step of the best-eval checkpoint to keep, if any. The step
            named by ``best.json`` is always kept as well.

    Returns:
        The directories that were removed.
    """
    found = list_checkpoints(directory)
    keep = {path for _, path in found[-keep_last:]}
    pointer = read_best(directory)
    for step in (best_step, pointer["step"] if pointer else None):
        if step is not None:
            keep.add(_step_dir(directory, step))
    removed = []
    for step, path in found:
        if path in keep:
            continue
        doomed = directory / f".deleting-step-{step:08d}-{os.getpid()}"
        os.rename(path, doomed)
        shutil.rmtree(doomed, ignore_errors=True)
        removed.append(path)
    return removed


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
    elif (path / _STATE_FILE).is_file():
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
