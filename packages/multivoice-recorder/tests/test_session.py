import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from multivoice_recorder import session
from multivoice_recorder.errors import SessionError
from multivoice_recorder.session import SessionManifest, take_name

MANIFEST = SessionManifest(
    speaker_id="spk1",
    session_id="s01",
    mic="condenser",
    interface="usb",
    room="treated booth",
    date="2026-12-15",
    prompt_set_version="draft",
)


def test_take_name() -> None:
    assert take_name("spk1", "s01", "tg-general-0001", 1) == "spk1_s01_tg-general-0001_take01.wav"
    assert take_name("spk1", "s01", "tg-general-0001", 12).endswith("_take12.wav")


def test_take_name_invalid() -> None:
    with pytest.raises(SessionError):
        take_name("spk1", "s01", "tg-general-0001", 0)


def test_manifest_round_trip(tmp_path: Path) -> None:
    session.save_manifest(tmp_path, MANIFEST)
    assert session.load_manifest(tmp_path) == MANIFEST


def test_load_manifest_missing(tmp_path: Path) -> None:
    with pytest.raises(SessionError):
        session.load_manifest(tmp_path)


def test_progress_round_trip(tmp_path: Path) -> None:
    accepted = {"tg-general-0001": "spk1_s01_tg-general-0001_take01.wav"}
    session.save_progress(tmp_path, accepted)
    assert session.load_progress(tmp_path) == accepted


def test_progress_empty(tmp_path: Path) -> None:
    assert session.load_progress(tmp_path) == {}


def test_next_take_number(tmp_path: Path) -> None:
    assert session.next_take_number(tmp_path, "spk1", "s01", "tg-general-0001") == 1
    (tmp_path / "spk1_s01_tg-general-0001_take01.wav").write_bytes(b"")
    (tmp_path / "spk1_s01_tg-general-0001_take02.wav").write_bytes(b"")
    assert session.next_take_number(tmp_path, "spk1", "s01", "tg-general-0001") == 3


def test_sidecar_path() -> None:
    assert session.sidecar_path(Path("a/take01.wav")) == Path("a/take01.json")


def test_write_sidecar(tmp_path: Path) -> None:
    path = tmp_path / "take01.json"
    session.write_sidecar(path, {"prompt_id": "tg-general-0001", "take": 1})
    assert json.loads(path.read_text(encoding="utf-8"))["take"] == 1


def test_write_wav_uses_pcm24(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}
    fake = types.ModuleType("soundfile")

    def write(path: object, data: object, samplerate: object, subtype: object) -> None:
        captured["samplerate"] = samplerate
        captured["subtype"] = subtype

    fake.write = write
    monkeypatch.setitem(sys.modules, "soundfile", fake)
    session.write_wav(tmp_path / "t.wav", np.zeros(100, dtype=np.float64), 48000)
    assert captured["subtype"] == "PCM_24"
    assert captured["samplerate"] == 48000
