"""Flow model: sampler, CFG, loss, and the fixed-batch overfit check."""

import math

import pytest

from multivoice_models import ConfigError, FlowConfig
from multivoice_models.errors import DataError
from multivoice_models.training.vocab import Vocab
from multivoice_text import Frontend

torch = pytest.importorskip("torch")

# Torch-gated imports must follow importorskip so the module skips without torch.
from multivoice_models.flow.matching import (  # noqa: E402
    flow_matching_loss,
    flow_matching_sums,
    sample_flow,
    solver_steps,
)
from multivoice_models.flow.model import FlowModel  # noqa: E402


def _tiny_model() -> FlowModel:
    return FlowModel(FlowConfig.tiny(), Vocab.for_language().size)


def _nonzero(model: FlowModel, seed: int = 0, std: float = 0.1) -> FlowModel:
    """Give every weight a non-zero value (adaLN-zero makes a fresh model output zeros)."""
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator) * std)
    return model.eval()


def _text_batch() -> tuple[torch.Tensor, torch.Tensor]:
    vocab = Vocab.for_language()
    ids = vocab.encode_text("Салом", Frontend("tg"))
    short = ids[:3]
    padded = short + [vocab.pad_id] * (len(ids) - len(short))
    tokens = torch.tensor([ids, padded], dtype=torch.long)
    lengths = torch.tensor([len(ids), len(short)])
    return tokens, lengths


@pytest.mark.parametrize("method", ["euler", "midpoint"])
def test_sampler_shape_and_no_nans(method: str) -> None:
    model = _tiny_model().eval()
    tokens, lengths = _text_batch()
    generator = torch.Generator().manual_seed(11)
    mel = sample_flow(model, tokens, lengths, 40, 4, 2.0, method, generator)
    assert mel.shape == (2, 40, model.mel_bins)
    assert torch.isfinite(mel).all()


def test_cfg_changes_output() -> None:
    model = _tiny_model().eval()
    # adaLN-zero makes a freshly initialised model output zeros whatever the
    # condition, so give every weight a small non-zero value first.
    torch.manual_seed(0)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.normal_(0.0, 0.02)
    tokens, lengths = _text_batch()

    def gen() -> torch.Generator:
        return torch.Generator().manual_seed(5)

    plain = sample_flow(model, tokens, lengths, 24, 4, 1.0, "euler", gen())
    guided = sample_flow(model, tokens, lengths, 24, 4, 2.0, "euler", gen())
    assert not torch.equal(plain, guided)


def test_loss_finite_with_full_text_dropout() -> None:
    model = _tiny_model()
    tokens, lengths = _text_batch()
    mel = torch.randn(2, 30, model.mel_bins)
    frames = torch.tensor([30, 24])
    loss = flow_matching_loss(model, mel, frames, tokens, lengths, 1e-5, 1.0)
    assert torch.isfinite(loss)


def test_fixed_batch_overfit() -> None:
    torch.manual_seed(0)
    model = _tiny_model()
    tokens, lengths = _text_batch()
    mel = torch.randn(2, 30, model.mel_bins)
    frames = torch.tensor([30, 24])

    def fixed_loss() -> float:
        generator = torch.Generator().manual_seed(3)
        loss = flow_matching_loss(model, mel, frames, tokens, lengths, 1e-5, 0.0, generator)
        return float(loss.detach())

    before = fixed_loss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for _ in range(20):
        optimizer.zero_grad()
        loss = flow_matching_loss(model, mel, frames, tokens, lengths, 1e-5, 0.2)
        loss.backward()
        optimizer.step()
    after = fixed_loss()
    assert after < before


def test_duration_predictor_rejected() -> None:
    with pytest.raises(ConfigError):
        FlowModel(FlowConfig(), Vocab.for_language().size)


def test_mel_shorter_than_text_rejected() -> None:
    model = _tiny_model()
    tokens, lengths = _text_batch()
    x = torch.randn(2, 2, model.mel_bins)
    t = torch.rand(2)
    frames = torch.tensor([2, 2])
    with pytest.raises(DataError):
        model(x, t, tokens, lengths, frames)


# --- M1: temporal position signal ------------------------------------------


def test_filler_frames_are_not_permutation_equivariant() -> None:
    model = _nonzero(_tiny_model())
    tokens = torch.tensor([[5, 6, 7]])
    lengths = torch.tensor([3])
    frames = torch.tensor([20])
    generator = torch.Generator().manual_seed(1)
    x = torch.randn(1, 20, model.mel_bins, generator=generator)
    t = torch.tensor([0.4])
    order = torch.cat([torch.arange(3), 3 + torch.randperm(17, generator=generator)])
    with torch.no_grad():
        out = model(x, t, tokens, lengths, frames)
        out_permuted_input = model(x[:, order], t, tokens, lengths, frames)
    # Without frame positions the filler region would be permutation-equivariant,
    # i.e. out_permuted_input == out[:, order] up to float noise (~1e-7).
    gap = (out_permuted_input - out[:, order]).abs().max()
    assert gap > 1e-3 * out.abs().max()


def test_identical_filler_frames_get_different_outputs() -> None:
    model = _nonzero(_tiny_model())
    tokens = torch.tensor([[5, 6, 7]])
    lengths = torch.tensor([3])
    x = torch.randn(1, 1, model.mel_bins).expand(1, 20, model.mel_bins).contiguous()
    with torch.no_grad():
        out = model(x, torch.tensor([0.4]), tokens, lengths, torch.tensor([20]))
    assert (out[:, 8] - out[:, 15]).abs().max() > 1e-3 * out.abs().max()


def test_padding_does_not_change_valid_frames() -> None:
    model = _nonzero(_tiny_model())
    tokens = torch.tensor([[5, 6, 7, 0, 0]])
    lengths = torch.tensor([3])
    generator = torch.Generator().manual_seed(2)
    valid = torch.randn(1, 12, model.mel_bins, generator=generator)
    junk = torch.randn(1, 8, model.mel_bins, generator=generator) * 50.0
    zeros = torch.zeros(1, 8, model.mel_bins)
    t = torch.tensor([0.7])
    frames = torch.tensor([12])
    with torch.no_grad():
        with_junk = model(torch.cat([valid, junk], 1), t, tokens, lengths, frames)
        with_zeros = model(torch.cat([valid, zeros], 1), t, tokens, lengths, frames)
        alone = model(valid, t, tokens, lengths, frames)
    torch.testing.assert_close(with_junk[:, :12], with_zeros[:, :12], atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(with_junk[:, :12], alone, atol=1e-5, rtol=1e-4)


def test_unconditional_branch_ignores_token_content() -> None:
    model = _nonzero(_tiny_model())
    x = torch.randn(2, 16, model.mel_bins)
    t = torch.tensor([0.3, 0.3])
    frames = torch.tensor([16, 16])
    drop = torch.zeros(2, dtype=torch.long)
    a = torch.tensor([[5, 6, 7], [8, 9, 10]])
    b = torch.tensor([[11, 12, 13], [3, 4, 5]])
    with torch.no_grad():
        torch.testing.assert_close(
            model(x, t, a, drop, frames), model(x, t, b, drop, frames), atol=1e-6, rtol=1e-5
        )


def test_length_validation_uses_per_example_lengths() -> None:
    model = _nonzero(_tiny_model())
    tokens = torch.tensor([[5, 6, 7, 8, 9], [5, 6, 7, 8, 9]])
    x = torch.randn(2, 10, model.mel_bins)
    t = torch.rand(2)
    # The padded token width (5) fits in 10 frames, but example 1 has 5 tokens
    # and only 4 valid frames.
    with pytest.raises(DataError):
        model(x, t, tokens, torch.tensor([3, 5]), torch.tensor([10, 4]))
    # A wide padded token tensor is fine when every valid length fits.
    wide = torch.randint(3, 20, (2, 40))
    out = model(x, t, wide, torch.tensor([4, 6]), torch.tensor([10, 7]))
    assert out.shape == (2, 10, model.mel_bins)


# --- sampler and loss: analytic checks with stub velocity fields -----------


class _Stub(torch.nn.Module):
    """Velocity field with a closed form; records how it is called."""

    mel_bins = 4

    def __init__(self, fn):  # type: ignore[no-untyped-def]
        super().__init__()
        self.fn = fn
        self.batch_sizes: list[int] = []

    def forward(self, x, t, tokens, token_lengths, frame_lengths, speaker=None):  # type: ignore[no-untyped-def]
        self.batch_sizes.append(x.shape[0])
        return self.fn(x, t, token_lengths)


def _noise(seed: int, b: int, n: int) -> torch.Tensor:
    return torch.randn(b, n, _Stub.mel_bins, generator=torch.Generator().manual_seed(seed))


def _run(stub: _Stub, steps: int, method: str, cfg: float = 1.0, seed: int = 3, n: int = 6):  # type: ignore[no-untyped-def]
    tokens = torch.tensor([[1, 2], [1, 2]])
    lengths = torch.tensor([2, 2])
    gen = torch.Generator().manual_seed(seed)
    return sample_flow(stub, tokens, lengths, n, steps, cfg, method, gen)  # type: ignore[arg-type]


@pytest.mark.parametrize("steps", [1, 3, 8])
def test_euler_integrates_linear_field_exactly_as_the_scheme_says(steps: int) -> None:
    a = -1.5
    out = _run(_Stub(lambda x, t, tl: a * x), steps, "euler")
    expected = _noise(3, 2, 6) * (1.0 + a / steps) ** steps
    torch.testing.assert_close(out, expected, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("steps", [1, 3, 8])
def test_midpoint_integrates_linear_field_with_second_order_factor(steps: int) -> None:
    a = -1.5
    h = a / steps
    out = _run(_Stub(lambda x, t, tl: a * x), steps, "midpoint")
    expected = _noise(3, 2, 6) * (1.0 + h + h * h / 2.0) ** steps
    torch.testing.assert_close(out, expected, atol=1e-6, rtol=1e-5)
    # ...which is closer to the exact exp(a) than Euler with the same steps.
    euler = _run(_Stub(lambda x, t, tl: a * x), steps, "euler")
    exact = _noise(3, 2, 6) * math.exp(a)
    assert (out - exact).abs().max() < (euler - exact).abs().max()


def test_time_dependence_separates_euler_from_midpoint() -> None:
    def field(x: torch.Tensor, t: torch.Tensor, tl: torch.Tensor) -> torch.Tensor:
        return t[:, None, None].expand_as(x)

    steps = 4
    x0 = _noise(3, 2, 6)
    euler = _run(_Stub(field), steps, "euler")
    midpoint = _run(_Stub(field), steps, "midpoint")
    # Left Riemann sum of t over [0, 1] vs the exact integral 1/2.
    torch.testing.assert_close(euler, x0 + (steps - 1) / (2 * steps), atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(midpoint, x0 + 0.5, atol=1e-6, rtol=1e-5)


def test_velocity_evaluations_follow_the_solver() -> None:
    euler, midpoint = _Stub(lambda x, t, tl: x * 0.0), _Stub(lambda x, t, tl: x * 0.0)
    _run(euler, 5, "euler")
    _run(midpoint, 3, "midpoint")
    assert len(euler.batch_sizes) == 5
    assert len(midpoint.batch_sizes) == 6  # two per step
    # Guidance doubles the batch, not the number of evaluations.
    guided = _Stub(lambda x, t, tl: x * 0.0)
    _run(guided, 5, "euler", cfg=2.0)
    assert guided.batch_sizes == [4] * 5


def test_solver_steps_converts_an_nfe_budget() -> None:
    assert solver_steps(8, "euler") == 8
    assert solver_steps(8, "midpoint") == 4
    with pytest.raises(ConfigError):
        solver_steps(7, "midpoint")
    with pytest.raises(ConfigError):
        solver_steps(0, "euler")
    with pytest.raises(ConfigError):
        solver_steps(4, "rk4")  # type: ignore[arg-type]


@pytest.mark.parametrize("scale", [0.0, 1.0, 2.5])
def test_cfg_interpolates_between_unconditional_and_conditional(scale: float) -> None:
    cond, uncond = 0.7, -0.3

    def field(x: torch.Tensor, t: torch.Tensor, token_lengths: torch.Tensor) -> torch.Tensor:
        value = torch.where(token_lengths > 0, cond, uncond).to(x.dtype)
        return value[:, None, None].expand_as(x)

    out = _run(_Stub(field), 1, "euler", cfg=scale)
    expected = _noise(3, 2, 6) + (uncond + scale * (cond - uncond))
    torch.testing.assert_close(out, expected, atol=1e-6, rtol=1e-5)


def test_sampler_padding_is_masked_and_valid_frames_unaffected() -> None:
    def field(x: torch.Tensor, t: torch.Tensor, tl: torch.Tensor) -> torch.Tensor:
        return -x + 1.0  # would leak a constant into padding if it were not masked

    tokens = torch.tensor([[1, 2], [1, 2]])
    lengths = torch.tensor([2, 2])
    frame_lengths = torch.tensor([6, 3])
    gen = torch.Generator().manual_seed(3)
    out = sample_flow(
        _Stub(field),
        tokens,
        lengths,
        6,
        4,
        1.0,
        "euler",
        gen,
        frame_lengths=frame_lengths,  # type: ignore[arg-type]
    )
    assert out[1, 3:].abs().max() == 0.0
    full = _run(_Stub(field), 4, "euler")
    torch.testing.assert_close(out[0], full[0])
    for bad in (torch.tensor([6, 7]), torch.tensor([0, 3]), torch.tensor([6])):
        with pytest.raises(ConfigError):
            sample_flow(
                _Stub(field),
                tokens,
                lengths,
                6,
                4,
                frame_lengths=bad,  # type: ignore[arg-type]
            )


def test_real_model_sampling_with_individual_lengths() -> None:
    model = _nonzero(_tiny_model())
    tokens, lengths = _text_batch()
    frames = torch.tensor([30, 18])
    out = sample_flow(
        model,
        tokens,
        lengths,
        30,
        4,
        2.0,
        "euler",
        torch.Generator().manual_seed(4),
        frame_lengths=frames,
    )
    assert out[1, 18:].abs().max() == 0.0
    assert torch.isfinite(out).all()
    assert out[1, :18].abs().max() > 0.0


def test_loss_sums_count_valid_elements_only() -> None:
    model = _tiny_model()
    tokens, lengths = _text_batch()
    mel = torch.randn(2, 30, model.mel_bins)
    frames = torch.tensor([30, 12])
    total, count = flow_matching_sums(model, mel, frames, tokens, lengths, 1e-5)
    assert count.item() == (30 + 12) * model.mel_bins
    loss = flow_matching_loss(model, mel, frames, tokens, lengths, 1e-5, 0.0, torch.Generator())
    assert torch.isfinite(loss)
    assert total.item() >= 0.0
