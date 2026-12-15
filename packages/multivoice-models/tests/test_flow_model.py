"""Flow model: sampler, CFG, loss, and the fixed-batch overfit check."""

import pytest

from multivoice_models import ConfigError, FlowConfig
from multivoice_models.errors import DataError
from multivoice_models.training.vocab import Vocab
from multivoice_text import Frontend

torch = pytest.importorskip("torch")

# Torch-gated imports must follow importorskip so the module skips without torch.
from multivoice_models.flow.matching import flow_matching_loss, sample_flow  # noqa: E402
from multivoice_models.flow.model import FlowModel  # noqa: E402


def _tiny_model() -> FlowModel:
    return FlowModel(FlowConfig.tiny(), Vocab.for_language().size)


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
        return float(loss)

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
