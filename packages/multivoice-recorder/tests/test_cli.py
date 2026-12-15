import json
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import pytest

from multivoice_recorder import session
from multivoice_recorder.cli import Prompt, load_prompts, main, run_session
from multivoice_recorder.session import SessionManifest

SR = 48000
MANIFEST = SessionManifest(
    speaker_id="spk",
    session_id="s01",
    mic="m",
    interface="i",
    room="r",
    date="2026-12-15",
    prompt_set_version="draft",
)
PROMPTS = [
    Prompt("tg-general-0001", "Ман имрӯз ба бозор меравам.", "general"),
    Prompt("tg-general-0002", "Мо ҳар рӯз кор мекунем.", "general"),
]


def _clean_samples() -> np.ndarray:
    t = np.arange(SR) / SR
    speech = 0.3 * np.sin(2.0 * np.pi * 220.0 * t)
    return np.concatenate([np.zeros(int(0.1 * SR)), speech, np.zeros(int(0.1 * SR))])


class FakeCapture:
    def __init__(self, samples: np.ndarray) -> None:
        self.samples = samples
        self.starts = 0
        self.stops = 0
        self.played = 0

    def start(self, sample_rate: int, channels: int) -> None:
        self.starts += 1

    def stop(self) -> np.ndarray:
        self.stops += 1
        return self.samples

    def play(self, samples: np.ndarray, sample_rate: int) -> None:
        self.played += 1


def _input(keys: list[str]) -> Callable[[str], str]:
    iterator: Iterator[str] = iter(keys)

    def input_fn(prompt: str) -> str:
        return next(iterator)

    return input_fn


@pytest.fixture(autouse=True)
def _no_real_wav(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(session, "write_wav", lambda path, samples, sr: path.write_bytes(b""))


def test_accept_all(tmp_path: Path) -> None:
    capture = FakeCapture(_clean_samples())
    out: list[str] = []
    keys = ["", "", "a", "", "", "a"]
    count = run_session(
        PROMPTS, MANIFEST, tmp_path, capture, input_fn=_input(keys), output_fn=out.append
    )
    assert count == 2
    assert capture.starts == 2
    assert len(session.load_progress(tmp_path)) == 2
    wav = tmp_path / "spk_s01_tg-general-0001_take01.wav"
    assert wav.exists()
    sidecar = json.loads(session.sidecar_path(wav).read_text(encoding="utf-8"))
    assert sidecar["prompt_id"] == "tg-general-0001"
    assert sidecar["qc"]["status"] == "pass"


def test_retake_then_accept(tmp_path: Path) -> None:
    capture = FakeCapture(_clean_samples())
    keys = ["", "", "r", "", "", "a"]
    count = run_session(
        [PROMPTS[0]], MANIFEST, tmp_path, capture, input_fn=_input(keys), output_fn=lambda _: None
    )
    assert count == 1
    assert capture.starts == 2
    accepted = session.load_progress(tmp_path)
    assert accepted["tg-general-0001"].endswith("_take02.wav")


def test_skip(tmp_path: Path) -> None:
    capture = FakeCapture(_clean_samples())
    keys = ["", "", "s", "", "", "a"]
    count = run_session(
        PROMPTS, MANIFEST, tmp_path, capture, input_fn=_input(keys), output_fn=lambda _: None
    )
    assert count == 1
    assert set(session.load_progress(tmp_path)) == {"tg-general-0002"}


def test_quit(tmp_path: Path) -> None:
    capture = FakeCapture(_clean_samples())
    keys = ["", "", "q"]
    count = run_session(
        PROMPTS, MANIFEST, tmp_path, capture, input_fn=_input(keys), output_fn=lambda _: None
    )
    assert count == 0
    assert capture.starts == 1
    assert session.load_progress(tmp_path) == {}


def test_playback(tmp_path: Path) -> None:
    capture = FakeCapture(_clean_samples())
    keys = ["", "", "p", "a"]
    count = run_session(
        [PROMPTS[0]], MANIFEST, tmp_path, capture, input_fn=_input(keys), output_fn=lambda _: None
    )
    assert count == 1
    assert capture.played == 1


def test_resume_skips_accepted(tmp_path: Path) -> None:
    session.save_progress(tmp_path, {"tg-general-0001": "spk_s01_tg-general-0001_take01.wav"})
    capture = FakeCapture(_clean_samples())
    out: list[str] = []
    keys = ["", "", "a"]
    count = run_session(
        PROMPTS, MANIFEST, tmp_path, capture, input_fn=_input(keys), output_fn=out.append
    )
    assert count == 2
    assert capture.starts == 1
    assert any("skipping" in line for line in out)


def test_unknown_key(tmp_path: Path) -> None:
    capture = FakeCapture(_clean_samples())
    out: list[str] = []
    keys = ["", "", "x", "a"]
    count = run_session(
        [PROMPTS[0]], MANIFEST, tmp_path, capture, input_fn=_input(keys), output_fn=out.append
    )
    assert count == 1
    assert any("Unknown key" in line for line in out)


def test_load_prompts(tmp_path: Path) -> None:
    directory = tmp_path / "prompts"
    directory.mkdir()
    header = "id\ttext\tcategory\tsource\tlicense"
    row = "tg-general-0001\tМан имрӯз ба бозор меравам.\tgeneral\tmultivoice-authors\tCC0-1.0"
    (directory / "general.tsv").write_text(f"{header}\n{row}\n", encoding="utf-8")
    prompts = load_prompts(directory)
    assert len(prompts) == 1
    assert prompts[0].id == "tg-general-0001"
    assert prompts[0].category == "general"


def test_main_writes_room_to_manifest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    prompts = tmp_path / "prompts"
    prompts.mkdir()
    header = "id\ttext\tcategory\tsource\tlicense"
    row = "tg-general-0001\tМан имрӯз ба бозор меравам.\tgeneral\tmultivoice-authors\tCC0-1.0"
    (prompts / "general.tsv").write_text(f"{header}\n{row}\n", encoding="utf-8")
    capture = FakeCapture(_clean_samples())
    monkeypatch.setattr("multivoice_recorder.cli.SounddeviceCapture", lambda: capture)
    seen: list[SessionManifest] = []

    def fake_run(
        prompt_list: list[Prompt], manifest: SessionManifest, directory: Path, device: FakeCapture
    ) -> int:
        seen.append(manifest)
        session.save_manifest(directory, manifest)
        return 0

    monkeypatch.setattr("multivoice_recorder.cli.run_session", fake_run)
    session_dir = tmp_path / "session"
    code = main(
        [
            "--prompts",
            str(prompts),
            "--session-dir",
            str(session_dir),
            "--speaker",
            "spk1",
            "--session",
            "s01",
            "--room",
            "treated booth",
        ]
    )
    assert code == 0
    assert seen[0].room == "treated booth"
    assert session.load_manifest(session_dir).room == "treated booth"


def test_main_no_prompts(tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    code = main(
        [
            "--prompts",
            str(empty),
            "--session-dir",
            str(tmp_path),
            "--speaker",
            "s",
            "--session",
            "s01",
        ]
    )
    assert code == 1
