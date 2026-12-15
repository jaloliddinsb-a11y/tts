import importlib.util
import math
import sys
import types

import numpy as np
import pytest

from multivoice_data.align import CtcForcedAligner, UniformAligner
from multivoice_data.errors import DataError, OptionalDependencyError

SR = 16000


class TestUniformAligner:
    def test_equal_spans(self):
        audio = np.zeros(SR)
        spans = UniformAligner().align(audio, SR, ["a", "b", "c"])
        assert [s.label for s in spans] == ["a", "b", "c"]
        assert spans[0].start_s == 0.0
        assert spans[-1].end_s == pytest.approx(1.0)
        for span in spans:
            assert span.end_s - span.start_s == pytest.approx(1.0 / 3.0)
            assert span.confidence == 0.0

    def test_empty_tokens(self):
        assert UniformAligner().align(np.zeros(SR), SR, []) == []

    def test_empty_audio_raises(self):
        with pytest.raises(DataError):
            UniformAligner().align(np.zeros(0), SR, ["a"])

    def test_non_mono_raises(self):
        with pytest.raises(DataError):
            UniformAligner().align(np.zeros((SR, 2)), SR, ["a"])


class FakeTensor:
    def __init__(self, data):
        self.data = data

    def unsqueeze(self, dim):
        return FakeTensor([self.data])

    def __getitem__(self, index):
        return FakeTensor(self.data[index])

    def tolist(self):
        return self.data


def fake_forced_align(log_probs, targets, blank=0):
    frames = len(log_probs.data[0])
    ids = targets.data[0]
    per = frames // len(ids)
    labels = []
    for i, token_id in enumerate(ids):
        count = per if i < len(ids) - 1 else frames - per * (len(ids) - 1)
        labels.extend([token_id] * count)
    scores = [math.log(0.9)] * frames
    return FakeTensor([labels]), FakeTensor([scores])


@pytest.fixture
def fake_torch(monkeypatch):
    torch_module = types.ModuleType("torch")
    torch_module.int32 = "int32"
    torch_module.from_numpy = lambda array: FakeTensor(np.asarray(array).tolist())
    torch_module.tensor = lambda data, dtype=None: FakeTensor(data)
    torchaudio_module = types.ModuleType("torchaudio")
    functional_module = types.ModuleType("torchaudio.functional")
    functional_module.forced_align = fake_forced_align
    torchaudio_module.functional = functional_module
    monkeypatch.setitem(sys.modules, "torch", torch_module)
    monkeypatch.setitem(sys.modules, "torchaudio", torchaudio_module)
    monkeypatch.setitem(sys.modules, "torchaudio.functional", functional_module)
    return torch_module


def make_aligner():
    def emit(audio, sample_rate):
        return np.full((12, 5), math.log(0.02))

    return CtcForcedAligner(emit, {"a": 1, "b": 2, "c": 3}, blank_id=0)


class TestCtcForcedAligner:
    def test_spans_from_fake_emissions(self, fake_torch):
        spans = make_aligner().align(np.ones(SR), SR, ["a", "b", "c"])
        assert [s.label for s in spans] == ["a", "b", "c"]
        assert spans[0].start_s == 0.0
        assert spans[-1].end_s == pytest.approx(1.0)
        for span in spans:
            assert span.end_s - span.start_s == pytest.approx(1.0 / 3.0)
            assert span.confidence == pytest.approx(0.9, abs=1e-9)

    def test_blank_separated_repeats_kept(self, fake_torch, monkeypatch):
        functional = sys.modules["torchaudio.functional"]

        def align_blank(log_probs, targets, blank=0):
            return FakeTensor([[1, 0, 1]]), FakeTensor([[math.log(0.9)] * 3])

        monkeypatch.setattr(functional, "forced_align", align_blank)
        spans = make_aligner().align(np.ones(SR), SR, ["a", "a"])
        assert [s.label for s in spans] == ["a", "a"]
        assert len(spans) == 2
        assert spans[0].end_s <= spans[1].start_s

    def test_mismatched_sequence_raises(self, fake_torch, monkeypatch):
        functional = sys.modules["torchaudio.functional"]

        def align_wrong(log_probs, targets, blank=0):
            return FakeTensor([[1, 1]]), FakeTensor([[math.log(0.9)] * 2])

        monkeypatch.setattr(functional, "forced_align", align_wrong)
        with pytest.raises(DataError, match="does not match"):
            make_aligner().align(np.ones(SR), SR, ["a", "a"])

    def test_unknown_token(self, fake_torch):
        with pytest.raises(DataError, match="vocabulary"):
            make_aligner().align(np.ones(SR), SR, ["a", "z"])

    def test_emissions_too_short(self, fake_torch):
        aligner = CtcForcedAligner(lambda audio, sr: np.zeros((2, 5)), {"a": 1})
        with pytest.raises(DataError):
            aligner.align(np.ones(SR), SR, ["a", "a", "a"])

    def test_empty_tokens(self, fake_torch):
        assert make_aligner().align(np.ones(SR), SR, []) == []

    def test_empty_audio_raises(self, fake_torch):
        with pytest.raises(DataError):
            make_aligner().align(np.zeros(0), SR, ["a"])

    @pytest.mark.skipif(
        importlib.util.find_spec("torchaudio") is not None,
        reason="torchaudio installed; missing-extra path not reachable",
    )
    def test_missing_extra_raises(self):
        with pytest.raises(OptionalDependencyError):
            make_aligner().align(np.ones(SR), SR, ["a"])

    @pytest.mark.skipif(
        importlib.util.find_spec("torchaudio") is None,
        reason="requires the 'align' extra (torchaudio)",
    )
    def test_real_torchaudio(self):
        import torch
        from torchaudio import functional as ta_functional

        frames, vocab = 30, 4
        ids = [1, 2, 3]
        log_probs = torch.full((frames, vocab), math.log(0.01))
        for i, token_id in enumerate(ids):
            log_probs[i * 10 : (i + 1) * 10, token_id] = math.log(0.97)

        def emit(audio, sample_rate):
            return log_probs.numpy()

        aligner = CtcForcedAligner(emit, {"a": 1, "b": 2, "c": 3})
        spans = aligner.align(np.ones(SR), SR, ["a", "b", "c"])
        assert [s.label for s in spans] == ["a", "b", "c"]
        assert spans[0].start_s == 0.0
        assert spans[-1].end_s == pytest.approx(1.0)
        assert all(s.confidence > 0.5 for s in spans)
        assert ta_functional is not None
