"""Conditional flow matching objective and ODE sampler for multivoice-flow.

Requires the ``train`` extra (torch). Training uses the optimal-transport
path ``x_t = (1 - (1 - sigma_min) t) x0 + t x1`` with velocity target
``x1 - (1 - sigma_min) x0`` and classifier-free guidance dropout of the
text condition. Inference integrates the learned velocity from noise to
mel with an Euler or midpoint solver.

Cost accounting: the config's ``nfe`` counts velocity-field evaluations.
Euler spends one per solver step and midpoint two, so ``sample_flow``
takes solver *steps*; ``solver_steps`` converts an NFE budget. Guidance
runs the conditional and unconditional branches as one doubled batch,
which does not change the count.
"""

from typing import Literal, cast

import torch
from torch import Tensor

from multivoice_models.errors import ConfigError
from multivoice_models.flow.model import FlowModel

__all__ = ["flow_matching_loss", "flow_matching_sums", "sample_flow", "solver_steps"]


def flow_matching_sums(
    model: FlowModel,
    mel: Tensor,
    frame_lengths: Tensor,
    tokens: Tensor,
    token_lengths: Tensor,
    sigma_min: float,
    text_dropout: float = 0.0,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor]:
    """Return the summed squared velocity error and the valid element count.

    Aggregating these two across batches (instead of averaging per-batch
    means) weights every valid mel element equally, whatever the batch size.

    Args:
        model: Velocity field to train.
        mel: Target log-mel of shape (B, T, mel_bins).
        frame_lengths: Valid frame counts, shape (B,).
        tokens: Phoneme token ids, shape (B, L).
        token_lengths: Valid token counts, shape (B,).
        sigma_min: OT-path noise floor.
        text_dropout: Per-sample probability of dropping the text condition.
        generator: Optional RNG for time, noise, and dropout draws; None uses
            the global torch RNG (whose state is checkpointed for resume).

    Returns:
        ``(squared_error_sum, element_count)`` over valid mel elements, both
        scalar tensors.
    """
    b, t, m = mel.shape
    times = torch.rand(b, device=mel.device, generator=generator)
    noise = torch.randn(mel.shape, device=mel.device, generator=generator, dtype=mel.dtype)
    if text_dropout > 0.0:
        drop = torch.rand(b, device=mel.device, generator=generator) < text_dropout
        token_lengths = torch.where(drop, torch.zeros_like(token_lengths), token_lengths)
    coef = times[:, None, None]
    x_t = (1.0 - (1.0 - sigma_min) * coef) * noise + coef * mel
    target = mel - (1.0 - sigma_min) * noise
    pred = cast(Tensor, model(x_t, times, tokens, token_lengths, frame_lengths))
    mask = torch.arange(t, device=mel.device)[None, :] < frame_lengths[:, None]
    weights = mask.unsqueeze(-1).to(pred.dtype)
    error = (pred - target).square() * weights
    return error.sum(), weights.sum() * m


def flow_matching_loss(
    model: FlowModel,
    mel: Tensor,
    frame_lengths: Tensor,
    tokens: Tensor,
    token_lengths: Tensor,
    sigma_min: float,
    text_dropout: float = 0.0,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Return the masked MSE of the OT-CFM velocity prediction.

    Args:
        model: Velocity field to train.
        mel: Target log-mel of shape (B, T, mel_bins).
        frame_lengths: Valid frame counts, shape (B,).
        tokens: Phoneme token ids, shape (B, L).
        token_lengths: Valid token counts, shape (B,).
        sigma_min: OT-path noise floor.
        text_dropout: Per-sample probability of dropping the text condition.
        generator: Optional RNG for time, noise, and dropout draws; None uses
            the global torch RNG (whose state is checkpointed for resume).

    Returns:
        Scalar mean squared error over valid mel elements.
    """
    total, count = flow_matching_sums(
        model, mel, frame_lengths, tokens, token_lengths, sigma_min, text_dropout, generator
    )
    return total / count.clamp(min=1.0)


def solver_steps(nfe: int, method: Literal["euler", "midpoint"]) -> int:
    """Convert a velocity-evaluation budget into ODE solver steps.

    Args:
        nfe: Velocity-field evaluations available per sample.
        method: Euler (one evaluation per step) or midpoint (two).

    Returns:
        The number of solver steps that spends exactly ``nfe`` evaluations.

    Raises:
        ConfigError: If the method is unknown or the budget does not fit it.
    """
    if method == "euler":
        evaluations_per_step = 1
    elif method == "midpoint":
        evaluations_per_step = 2
    else:
        raise ConfigError(f"unknown sampler method {method!r}")
    if nfe < evaluations_per_step or nfe % evaluations_per_step != 0:
        raise ConfigError(f"nfe={nfe} is not a positive multiple of {evaluations_per_step}")
    return nfe // evaluations_per_step


@torch.no_grad()
def sample_flow(
    model: FlowModel,
    tokens: Tensor,
    token_lengths: Tensor,
    n_frames: int,
    steps: int,
    cfg_scale: float = 1.0,
    method: Literal["euler", "midpoint"] = "euler",
    generator: torch.Generator | None = None,
    speaker: Tensor | None = None,
    frame_lengths: Tensor | None = None,
) -> Tensor:
    """Generate a log-mel by integrating the velocity field from t=0 to t=1.

    Args:
        model: Trained velocity field (eval mode recommended).
        tokens: Phoneme token ids, shape (B, L).
        token_lengths: Valid token counts, shape (B,).
        n_frames: Padded mel length in frames; at least max(token_lengths).
        steps: Number of ODE solver steps. Euler evaluates the velocity once
            per step and midpoint twice; use ``solver_steps`` to turn an NFE
            budget into steps.
        cfg_scale: Classifier-free guidance scale on text; 1.0 disables CFG.
        method: Euler or midpoint solver.
        generator: Optional RNG for the initial noise.
        speaker: Optional global speaker embedding, shape (B, hidden).
        frame_lengths: Per-example valid frame counts, shape (B,), each at most
            ``n_frames``. None means every example uses all ``n_frames``.
            Frames past an example's length are padding: they are masked in
            attention, held at zero throughout, and returned as zeros.

    Returns:
        Generated log-mel of shape (B, n_frames, mel_bins).

    Raises:
        ConfigError: If steps is not positive, the method is unknown, or
            ``frame_lengths`` has an invalid shape or range.
    """
    if steps < 1:
        raise ConfigError("steps must be at least 1")
    if method not in ("euler", "midpoint"):
        raise ConfigError(f"unknown sampler method {method!r}")
    b = tokens.shape[0]
    device = tokens.device
    if frame_lengths is None:
        frame_lengths = torch.full((b,), n_frames, device=device, dtype=torch.long)
    else:
        frame_lengths = frame_lengths.to(device=device, dtype=torch.long)
        if frame_lengths.shape != (b,):
            raise ConfigError("frame_lengths must have shape (batch,)")
        if bool((frame_lengths < 1).any()) or bool((frame_lengths > n_frames).any()):
            raise ConfigError("frame_lengths must be in [1, n_frames]")
    valid = (torch.arange(n_frames, device=device)[None, :] < frame_lengths[:, None]).unsqueeze(-1)
    x = torch.randn(b, n_frames, model.mel_bins, device=device, generator=generator) * valid
    uncond_lengths = torch.zeros_like(token_lengths)
    dt = 1.0 / steps

    def velocity(x_in: Tensor, t_val: float) -> Tensor:
        """Evaluate the (optionally guided) velocity at a scalar time."""
        t_batch = torch.full((b,), t_val, device=device)
        if cfg_scale == 1.0:
            v = model(x_in, t_batch, tokens, token_lengths, frame_lengths, speaker)
            return cast(Tensor, v) * valid
        sp2 = torch.cat([speaker, speaker], dim=0) if speaker is not None else None
        v = cast(
            Tensor,
            model(
                torch.cat([x_in, x_in], dim=0),
                torch.cat([t_batch, t_batch], dim=0),
                torch.cat([tokens, tokens], dim=0),
                torch.cat([token_lengths, uncond_lengths], dim=0),
                torch.cat([frame_lengths, frame_lengths], dim=0),
                sp2,
            ),
        )
        v_cond, v_uncond = v.chunk(2, dim=0)
        return (v_uncond + cfg_scale * (v_cond - v_uncond)) * valid

    for i in range(steps):
        t_val = i * dt
        if method == "euler":
            x = x + dt * velocity(x, t_val)
        else:
            x_mid = x + 0.5 * dt * velocity(x, t_val)
            x = x + dt * velocity(x_mid, t_val + 0.5 * dt)
    return x
