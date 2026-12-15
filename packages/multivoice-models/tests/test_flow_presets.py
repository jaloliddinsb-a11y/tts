"""Preset sizes and validation for the flow skeleton configs."""

import time

import pytest

from multivoice_models import ConfigError, FlowConfig
from multivoice_models.training.vocab import Vocab

torch = pytest.importorskip("torch")

# Torch-gated imports must follow importorskip so the module skips without torch.
from multivoice_models.flow.model import FlowModel  # noqa: E402


def test_tiny_parameter_count() -> None:
    model = FlowModel(FlowConfig.tiny(), Vocab.for_language().size)
    count = model.num_parameters()
    assert 1_000_000 <= count <= 3_000_000


def test_base_parameter_count() -> None:
    with torch.device("meta"):
        model = FlowModel(FlowConfig.base(), Vocab.for_language().size)
    count = model.num_parameters()
    assert 150_000_000 <= count <= 300_000_000


def test_tiny_step_is_fast_on_cpu() -> None:
    model = FlowModel(FlowConfig.tiny(), Vocab.for_language().size)
    x = torch.randn(2, 32, model.mel_bins)
    t = torch.rand(2)
    tokens = torch.randint(3, Vocab.for_language().size, (2, 6))
    lengths = torch.tensor([6, 6])
    frames = torch.tensor([32, 32])
    start = time.perf_counter()
    loss = model(x, t, tokens, lengths, frames).square().mean()
    loss.backward()
    assert time.perf_counter() - start < 5.0


def test_presets_use_filler_tokens() -> None:
    assert FlowConfig.tiny().duration_predictor is False
    assert FlowConfig.base().duration_predictor is False


@pytest.mark.parametrize(
    "overrides",
    [
        {"n_fft": 0},
        {"hop_length": 0},
        {"win_length": 2048},
        {"fmin": -1.0},
        {"fmax": 24000.0},
        {"text_layers": 0},
        {"ffn_mult": 0},
        {"sigma_min": 1.0},
        {"text_cfg_dropout": 1.5},
    ],
)
def test_new_field_validation(overrides: dict[str, object]) -> None:
    with pytest.raises(ConfigError):
        FlowConfig(**overrides)
