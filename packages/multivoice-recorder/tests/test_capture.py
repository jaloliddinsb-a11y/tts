"""SounddeviceCapture against a mocked ``sounddevice`` module (no PortAudio)."""

import sys
import types
from typing import Any, ClassVar

import numpy as np
import pytest

from multivoice_recorder.cli import SounddeviceCapture
from multivoice_recorder.errors import CaptureError


class PortAudioError(Exception):
    """Stand-in for sounddevice.PortAudioError."""


class Flags:
    """Stand-in for sounddevice.CallbackFlags."""

    def __init__(self, text: str = "") -> None:
        self.text = text

    def __bool__(self) -> bool:
        return bool(self.text)

    def __str__(self) -> str:
        return self.text


class FakeStream:
    instances: ClassVar[list["FakeStream"]] = []
    open_error: ClassVar[Exception | None] = None
    start_error: ClassVar[Exception | None] = None

    def __init__(self, **kwargs: Any) -> None:
        if FakeStream.open_error is not None:
            raise FakeStream.open_error
        self.kwargs = kwargs
        self.callback = kwargs["callback"]
        self.samplerate = float(kwargs["samplerate"])
        self.channels = kwargs["channels"]
        self.latency = 0.012
        self.device = 3
        self.calls: list[str] = []
        FakeStream.instances.append(self)

    def start(self) -> None:
        self.calls.append("start")
        if FakeStream.start_error is not None:
            raise FakeStream.start_error

    def stop(self) -> None:
        self.calls.append("stop")

    def close(self) -> None:
        self.calls.append("close")


@pytest.fixture
def fake_sd(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    FakeStream.instances = []
    FakeStream.open_error = None
    FakeStream.start_error = None
    module = types.ModuleType("sounddevice")
    module.PortAudioError = PortAudioError  # type: ignore[attr-defined]
    module.InputStream = FakeStream  # type: ignore[attr-defined]
    devices = [
        {"name": "Speakers", "max_input_channels": 0, "default_samplerate": 44100.0, "hostapi": 0},
        {"name": "Mic A", "max_input_channels": 2, "default_samplerate": 48000.0, "hostapi": 0},
        {"name": "Mic B", "max_input_channels": 1, "default_samplerate": 44100.0, "hostapi": 0},
        {
            "name": "USB Interface",
            "max_input_channels": 2,
            "default_samplerate": 48000.0,
            "hostapi": 1,
        },
    ]
    module.query_devices = lambda index=None: devices if index is None else devices[index]  # type: ignore[attr-defined]
    module.query_hostapis = lambda index: {"name": ["ALSA", "JACK"][index]}  # type: ignore[attr-defined]
    played: list[Any] = []
    module.play = lambda data, rate: played.append((data, rate))  # type: ignore[attr-defined]
    module.wait = lambda: None  # type: ignore[attr-defined]
    module.played = played  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sounddevice", module)
    return module


def _block(value: float, frames: int = 480, channels: int = 1) -> np.ndarray:
    return np.full((frames, channels), value, dtype=np.float32)


def test_stream_is_opened_as_float32_with_requested_device(fake_sd: types.ModuleType) -> None:
    capture = SounddeviceCapture(device=3)
    capture.start(48000, 1)
    kwargs = FakeStream.instances[0].kwargs
    assert kwargs["dtype"] == "float32"
    assert kwargs["samplerate"] == 48000
    assert kwargs["channels"] == 1
    assert kwargs["device"] == 3
    assert callable(kwargs["callback"])
    capture.abort()


def test_callback_buffers_float32_and_stop_returns_float64(fake_sd: types.ModuleType) -> None:
    capture = SounddeviceCapture()
    capture.start(48000, 1)
    stream = FakeStream.instances[0]
    stream.callback(_block(0.25), 480, None, Flags())
    stream.callback(_block(-0.5), 480, None, Flags())
    result = capture.stop()
    assert result.samples.dtype == np.float64
    assert result.samples.shape == (960,)
    assert result.samples[0] == 0.25 and result.samples[-1] == -0.5
    assert result.issues == ()
    assert stream.calls == ["start", "stop", "close"]


def test_callback_copies_the_buffer(fake_sd: types.ModuleType) -> None:
    capture = SounddeviceCapture()
    capture.start(48000, 1)
    stream = FakeStream.instances[0]
    block = _block(0.1)
    stream.callback(block, 480, None, Flags())
    block[:] = 0.9  # PortAudio reuses its buffer after the callback returns
    assert capture.stop().samples[0] == pytest.approx(0.1)


def test_multichannel_keeps_shape(fake_sd: types.ModuleType) -> None:
    capture = SounddeviceCapture()
    capture.start(48000, 2)
    FakeStream.instances[0].callback(_block(0.1, channels=2), 480, None, Flags())
    assert capture.stop().samples.shape == (480, 2)


def test_overflow_flags_become_issues(fake_sd: types.ModuleType) -> None:
    capture = SounddeviceCapture()
    capture.start(48000, 1)
    stream = FakeStream.instances[0]
    stream.callback(_block(0.1), 480, None, Flags("input overflow"))
    stream.callback(_block(0.1), 480, None, Flags())
    stream.callback(_block(0.1), 480, None, Flags("input overflow"))
    assert capture.stop().issues == ("input overflow x2",)


def test_stream_facts_describe_negotiated_device(fake_sd: types.ModuleType) -> None:
    capture = SounddeviceCapture(device="USB")
    capture.start(48000, 1)
    stream = FakeStream.instances[0]
    stream.callback(_block(0.1), 480, None, Flags())
    facts = capture.stop().stream
    assert facts is not None
    assert facts["device_name"] == "USB Interface"
    assert facts["device_index"] == 3
    assert facts["host_api"] == "JACK"
    assert facts["sample_rate"] == 48000.0
    assert facts["sample_format"] == "float32"
    assert facts["hardware_bit_depth"] is None
    assert facts["requested_device"] == "USB"


def test_empty_capture_returns_no_samples(fake_sd: types.ModuleType) -> None:
    capture = SounddeviceCapture()
    capture.start(48000, 1)
    result = capture.stop()
    assert result.samples.size == 0
    assert FakeStream.instances[0].calls[-1] == "close"


def test_open_failure_is_translated(fake_sd: types.ModuleType) -> None:
    FakeStream.open_error = PortAudioError("Invalid sample rate")
    with pytest.raises(CaptureError, match="cannot open the input device / не удалось открыть"):
        SounddeviceCapture().start(48000, 1)


def test_bad_device_name_is_translated(fake_sd: types.ModuleType) -> None:
    FakeStream.open_error = ValueError("No input device matching 'nope'")
    with pytest.raises(CaptureError, match="nope"):
        SounddeviceCapture(device="nope").start(48000, 1)


def test_start_failure_closes_the_stream(fake_sd: types.ModuleType) -> None:
    FakeStream.start_error = PortAudioError("Device unavailable")
    capture = SounddeviceCapture()
    with pytest.raises(CaptureError, match="cannot start recording"):
        capture.start(48000, 1)
    assert FakeStream.instances[0].calls == ["start", "stop", "close"]
    capture.abort()  # idempotent


def test_abort_closes_stream_and_is_idempotent(fake_sd: types.ModuleType) -> None:
    capture = SounddeviceCapture()
    capture.start(48000, 1)
    capture.abort()
    capture.abort()
    assert FakeStream.instances[0].calls == ["start", "stop", "close"]
    with pytest.raises(CaptureError, match="not recording"):
        capture.stop()


def test_restart_releases_previous_stream(fake_sd: types.ModuleType) -> None:
    capture = SounddeviceCapture()
    capture.start(48000, 1)
    capture.start(48000, 1)
    assert FakeStream.instances[0].calls[-1] == "close"
    capture.abort()


def test_input_devices_lists_only_inputs(fake_sd: types.ModuleType) -> None:
    lines = SounddeviceCapture().input_devices()
    assert len(lines) == 3
    assert lines[0].startswith("1: Mic A [ALSA] 2 in")
    assert all("Speakers" not in line for line in lines)


def test_play_uses_float32(fake_sd: types.ModuleType) -> None:
    SounddeviceCapture().play(np.zeros(10), 48000)
    data, rate = fake_sd.played[0]  # type: ignore[attr-defined]
    assert data.dtype == np.float32 and rate == 48000


def test_play_failure_is_translated(fake_sd: types.ModuleType) -> None:
    def boom(data: object, rate: object) -> None:
        raise PortAudioError("no output")

    fake_sd.play = boom  # type: ignore[attr-defined]
    with pytest.raises(CaptureError, match="playback failed"):
        SounddeviceCapture().play(np.zeros(10), 48000)


def test_missing_sounddevice_is_actionable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "sounddevice", None)
    with pytest.raises(CaptureError, match=r"multivoice-recorder\[capture\]"):
        SounddeviceCapture()
