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
        {"n_fft": 1023},
        {"fmin": 12000.0},
        {"fmin": 13000.0},
        {"fmin": 9000.0, "fmax": 8000.0},
        {"sampler": "midpoint", "nfe": 7},
        {"sampler": "midpoint", "nfe": 1},
        {"sampler": "rk4"},
        {"precision": "fp64"},
        {"dit_layers": "4"},
        {"dit_layers": True},
        {"nfe": 4.0},
        {"cfg_text": float("nan")},
        {"ema_decay": float("inf")},
        {"streaming": 1},
        {"language": 5},
        {"speaker_prompt_seconds": (1.0,)},
        {"text_layers": 0},
        {"ffn_mult": 0},
        {"sigma_min": 1.0},
        {"text_cfg_dropout": 1.5},
    ],
)
def test_new_field_validation(overrides: dict[str, object]) -> None:
    with pytest.raises(ConfigError):
        FlowConfig(**overrides)


def test_valid_overrides_are_accepted_and_normalized() -> None:
    config = FlowConfig(fmin=0, fmax=8000, speaker_prompt_seconds=[2, 9], sampler="midpoint")
    assert config.fmax == 8000.0
    assert isinstance(config.fmin, float)
    assert config.speaker_prompt_seconds == (2.0, 9.0)
    assert FlowConfig(fmin=11999.0).fmax is None
