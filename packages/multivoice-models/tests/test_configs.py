import dataclasses

import pytest

from multivoice_models import ConfigError, FlowConfig, LmConfig


def test_flow_defaults_match_docs() -> None:
    config = FlowConfig()
    assert config.family == "multivoice-flow"
    assert config.language == "tg"
    assert config.sample_rate == 24000
    assert config.mel_bins == 100
    assert config.nfe == 8
    assert config.cfg_text == 2.0
    assert config.cfg_speaker == 2.0
    assert config.streaming is True
    assert config.precision == "bf16"
    assert config.ema_decay == 0.999
    assert config.speaker_prompt_seconds == (5.0, 15.0)


def test_lm_defaults_match_docs() -> None:
    config = LmConfig()
    assert config.family == "multivoice-lm"
    assert config.speech_token_rate_hz == 25
    assert config.lm_base_model == "Qwen/Qwen2.5-0.5B"
    assert config.sample_rate == 24000
    assert config.mel_bins == 100
    assert config.nfe == 8
    assert config.speaker_prompt_seconds == (3.0, 15.0)


@pytest.mark.parametrize(
    "overrides",
    [
        {"sample_rate": 0},
        {"mel_bins": -1},
        {"nfe": 0},
        {"ema_decay": 1.0},
        {"ema_decay": 0.0},
        {"dit_layers": 0},
        {"dit_hidden": 100, "dit_heads": 16},
        {"speaker_prompt_seconds": (15.0, 5.0)},
        {"speaker_prompt_seconds": (0.0, 5.0)},
    ],
)
def test_flow_invalid_values(overrides: dict[str, object]) -> None:
    with pytest.raises(ConfigError):
        FlowConfig(**overrides)


@pytest.mark.parametrize(
    "overrides",
    [
        {"sample_rate": 0},
        {"speech_token_rate_hz": 0},
        {"speech_codebook_size": -1},
        {"nfe": 0},
        {"ema_decay": 2.0},
        {"speaker_prompt_seconds": (15.0, 3.0)},
    ],
)
def test_lm_invalid_values(overrides: dict[str, object]) -> None:
    with pytest.raises(ConfigError):
        LmConfig(**overrides)


def test_configs_are_frozen() -> None:
    config = FlowConfig()
    with pytest.raises(dataclasses.FrozenInstanceError):
        config.nfe = 4


def test_config_override() -> None:
    config = dataclasses.replace(FlowConfig(), nfe=4, language="fa")
    assert config.nfe == 4
    assert config.language == "fa"
