import json
import sys
from pathlib import Path

import numpy as np
import pytest
from recorder_helpers import (
    PROMPTS,
    SR,
    STREAM,
    FakeCapture,
    clean_samples,
    make_manifest,
    scripted,
)

from multivoice_recorder import cli, session
from multivoice_recorder.cli import CaptureResult, Prompt, load_prompts, main, run_session
from multivoice_recorder.errors import CaptureError, SessionError
from multivoice_recorder.session import SessionManifest

MANIFEST = make_manifest()
HEADER = "id\ttext\tcategory\tsource\tlicense"
ROW = "tg-general-0001\tМан имрӯз ба бозор меравам.\tgeneral\tmultivoice-authors\tCC0-1.0"


def _run(
    tmp_path: Path,
    keys: list[str],
    capture: FakeCapture | None = None,
    prompts: list[Prompt] | None = None,
    manifest: SessionManifest | None = None,
) -> tuple[int, list[str], FakeCapture]:
    device = capture or FakeCapture()
    out: list[str] = []
    chosen = PROMPTS if prompts is None else prompts
    count = run_session(
        chosen,
        manifest or make_manifest(chosen),
        tmp_path,
        device,
        input_fn=scripted(keys),
        output_fn=out.append,
    )
    return count, out, device


def _sidecar(directory: Path, name: str) -> dict[str, object]:
    return json.loads((directory / name).read_text(encoding="utf-8"))


def _write_tsv(directory: Path, name: str = "general.tsv", rows: tuple[str, ...] = (ROW,)) -> Path:
    directory.mkdir(exist_ok=True)
    path = directory / name
    path.write_text("\n".join([HEADER, *rows]) + "\n", encoding="utf-8")
    return path


# --- the loop --------------------------------------------------------------


def test_accept_all_writes_verified_files(tmp_path: Path) -> None:
    count, _, device = _run(tmp_path, ["", "", "a", "", "", "a"])
    assert count == 2
    assert device.starts == 2
    assert len(session.load_progress(tmp_path)) == 2
    wav = tmp_path / "spk_s01_tg-general-0001_take01.wav"
    assert wav.exists()
    side = _sidecar(tmp_path, "spk_s01_tg-general-0001_take01.json")
    assert side["prompt_id"] == "tg-general-0001"
    assert side["decision"] == "accepted"
    assert side["room"] == "r"
    assert side["device"] == {"mic": "m", "interface": "i"}
    assert side["stream"]["device_name"] == "Fake Mic"  # type: ignore[index]
    assert side["wav"]["subtype"] == "PCM_24"  # type: ignore[index]
    assert side["qc"]["status"] == "pass"  # type: ignore[index]
    assert side["capture_issues"] == []
    assert not list(tmp_path.glob(".tmp-*"))
    assert not (tmp_path / session.LOCK_NAME).exists()


def test_qc_output_is_bilingual(tmp_path: Path) -> None:
    _, out, _ = _run(tmp_path, ["", "", "q"])
    text = "\n".join(out)
    assert "QC: ОК / PASS" in text
    assert "Fake Mic" in text
    assert "постоянная составляющая" in text and "DC offset" in text
    assert "device bit depth unknown" in text


def test_retake_keeps_rejected_take_and_accepts_next(tmp_path: Path) -> None:
    count, _, device = _run(tmp_path, ["", "", "r", "", "", "a"], prompts=[PROMPTS[0]])
    assert count == 1 and device.starts == 2
    accepted = session.load_progress(tmp_path)
    assert accepted["tg-general-0001"].endswith("_take02.wav")
    assert (tmp_path / "spk_s01_tg-general-0001_take01.wav").exists()
    assert _sidecar(tmp_path, "spk_s01_tg-general-0001_take01.json")["decision"] == "retake"


def test_skip_retains_files_but_not_progress(tmp_path: Path) -> None:
    count, out, _ = _run(tmp_path, ["", "", "s", "", "", "a"])
    assert count == 1
    assert set(session.load_progress(tmp_path)) == {"tg-general-0002"}
    assert _sidecar(tmp_path, "spk_s01_tg-general-0001_take01.json")["decision"] == "skipped"
    assert any("не попадут" in line for line in out)


def test_quit_records_decision(tmp_path: Path) -> None:
    count, _, device = _run(tmp_path, ["", "", "q"])
    assert count == 0 and device.starts == 1
    assert session.load_progress(tmp_path) == {}
    assert _sidecar(tmp_path, "spk_s01_tg-general-0001_take01.json")["decision"] == "quit"


def test_playback(tmp_path: Path) -> None:
    count, _, device = _run(tmp_path, ["", "", "p", "a"], prompts=[PROMPTS[0]])
    assert count == 1 and device.played == 1


def test_unknown_key(tmp_path: Path) -> None:
    count, out, _ = _run(tmp_path, ["", "", "x", "a"], prompts=[PROMPTS[0]])
    assert count == 1 and any("Unknown key" in line for line in out)


def test_orphan_sidecar_is_never_overwritten(tmp_path: Path) -> None:
    orphan = tmp_path / "spk_s01_tg-general-0001_take01.json"
    orphan.write_text('{"orphan": true}')
    _run(tmp_path, ["", "", "a"], prompts=[PROMPTS[0]])
    assert json.loads(orphan.read_text()) == {"orphan": True}
    assert session.load_progress(tmp_path)["tg-general-0001"].endswith("_take02.wav")


# --- resume (M1) -----------------------------------------------------------


def test_resume_skips_accepted_and_keeps_original_date(tmp_path: Path) -> None:
    _run(tmp_path, ["", "", "a", "", "", "q"], manifest=make_manifest(date="2026-01-01"))
    before = (tmp_path / "session.json").read_text()
    wav = tmp_path / "spk_s01_tg-general-0001_take01.wav"
    wav_before = wav.read_bytes()
    count, out, device = _run(
        tmp_path,
        ["", "", "a"],
        manifest=make_manifest(date="2026-02-02", room="another room"),
    )
    assert count == 2 and device.starts == 1
    assert any("skipping" in line for line in out)
    assert any("room differs" in line for line in out)
    assert (tmp_path / "session.json").read_text() == before
    assert json.loads(before)["date"] == "2026-01-01"
    assert wav.read_bytes() == wav_before
    side = _sidecar(tmp_path, "spk_s01_tg-general-0002_take02.json")
    assert side["room"] == "another room"


@pytest.mark.parametrize(
    "override",
    [{"speaker_id": "other"}, {"session_id": "s02"}, {"prompt_set_version": "v2"}],
)
def test_resume_with_other_identity_is_refused_before_writing(
    tmp_path: Path, override: dict[str, str]
) -> None:
    _run(tmp_path, ["", "", "a", "", "", "a"])
    snapshot = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    with pytest.raises(SessionError, match="cannot resume"):
        _run(tmp_path, [], manifest=make_manifest(**override))
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == snapshot


def test_resume_with_changed_prompt_text_is_refused(tmp_path: Path) -> None:
    _run(tmp_path, ["", "", "a"], prompts=[PROMPTS[0]])
    edited = [Prompt(PROMPTS[0].id, PROMPTS[0].text + " Ва ҳамин.", "general")]
    snapshot = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    device = FakeCapture()
    with pytest.raises(SessionError, match="prompt_fingerprint"):
        _run(tmp_path, [], capture=device, prompts=edited)
    assert device.starts == 0
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == snapshot


def test_resume_with_tampered_sidecar_text_is_refused(tmp_path: Path) -> None:
    _run(tmp_path, ["", "", "a"], prompts=[PROMPTS[0]])
    path = tmp_path / "spk_s01_tg-general-0001_take01.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["prompt_text"] = "Дигар матн."
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(SessionError, match="differs from the current prompt"):
        _run(tmp_path, [], prompts=[PROMPTS[0]])


@pytest.mark.parametrize("victim", ["wav", "json"])
def test_resume_with_missing_accepted_file_is_refused(tmp_path: Path, victim: str) -> None:
    _run(tmp_path, ["", "", "a"], prompts=[PROMPTS[0]])
    (tmp_path / f"spk_s01_tg-general-0001_take01.{victim}").unlink()
    device = FakeCapture()
    with pytest.raises(SessionError, match="missing"):
        _run(tmp_path, [], capture=device, prompts=[PROMPTS[0]])
    assert device.starts == 0


def test_progress_without_manifest_is_refused(tmp_path: Path) -> None:
    session.save_progress(tmp_path, {"tg-general-0001": "spk_s01_tg-general-0001_take01.wav"})
    with pytest.raises(SessionError, match=r"session\.json is missing"):
        _run(tmp_path, [])


def test_session_directory_is_locked_against_second_recorder(tmp_path: Path) -> None:
    with session.session_lock(tmp_path), pytest.raises(SessionError, match="in use"):
        _run(tmp_path, [])


def test_lock_is_released_after_interrupt_and_stream_aborted(tmp_path: Path) -> None:
    device = FakeCapture()
    keys = iter(["", "STOP"])

    def input_fn(prompt: str) -> str:
        key = next(keys)
        if key == "STOP":
            raise KeyboardInterrupt
        return key

    with pytest.raises(KeyboardInterrupt):
        run_session(
            PROMPTS, MANIFEST, tmp_path, device, input_fn=input_fn, output_fn=lambda _: None
        )
    assert device.aborts == 1
    assert not (tmp_path / session.LOCK_NAME).exists()
    assert session.load_progress(tmp_path) == {}
    count, _, _ = _run(tmp_path, ["", "", "q"])  # recovers: the directory is usable again
    assert count == 0


# --- capture faults (M4) ---------------------------------------------------


def test_overflow_fails_the_take_and_blocks_acceptance(tmp_path: Path) -> None:
    bad = CaptureResult(clean_samples(), ("input overflow x2",), dict(STREAM))
    capture = FakeCapture(bad, CaptureResult(clean_samples(), (), dict(STREAM)))
    count, out, _ = _run(tmp_path, ["", "", "a", "r", "", "", "a"], capture, [PROMPTS[0]])
    text = "\n".join(out)
    assert "QC: ОШИБКА / FAIL" in text
    assert "input overflow x2" in text and "сбои при записи" in text
    assert "cannot be accepted" in text
    assert count == 1
    first = _sidecar(tmp_path, "spk_s01_tg-general-0001_take01.json")
    assert first["capture_issues"] == ["input overflow x2"]
    assert first["qc"]["status"] == "fail"  # type: ignore[index]
    assert first["decision"] == "retake"
    assert session.load_progress(tmp_path)["tg-general-0001"].endswith("_take02.wav")


def test_empty_capture_offers_retry_without_writing(tmp_path: Path) -> None:
    empty = CaptureResult(np.zeros(0), (), dict(STREAM))
    capture = FakeCapture(empty, CaptureResult(clean_samples(), (), dict(STREAM)))
    count, out, _ = _run(tmp_path, ["", "", "r", "", "", "a"], capture, [PROMPTS[0]])
    assert any("No audio was captured" in line for line in out)
    assert count == 1
    assert session.load_progress(tmp_path)["tg-general-0001"].endswith("_take01.wav")


def test_nan_capture_is_rejected_not_written(tmp_path: Path) -> None:
    samples = clean_samples()
    samples[100] = np.nan
    capture = FakeCapture(CaptureResult(samples, (), dict(STREAM)))
    count, out, _ = _run(tmp_path, ["", "", "q"], capture, [PROMPTS[0]])
    assert count == 0
    assert any("NaN" in line for line in out)
    assert not list(tmp_path.glob("*.wav"))


def test_device_start_failure_is_reported_and_retried(tmp_path: Path) -> None:
    capture = FakeCapture()
    capture.start_errors.append(CaptureError("cannot open the input device / нет устройства"))
    count, out, device = _run(tmp_path, ["", "r", "", "", "a"], capture, [PROMPTS[0]])
    assert count == 1
    assert any("cannot open the input device" in line for line in out)
    assert device.aborts == 1  # the stream is released after the failed start


def test_failure_then_quit(tmp_path: Path) -> None:
    capture = FakeCapture()
    capture.start_errors.append(CaptureError("boom"))
    count, out, _ = _run(tmp_path, ["", "x", "q"], capture, [PROMPTS[0]])
    assert count == 0 and any("Session finished" in line for line in out)


def test_disk_error_is_reported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*args: object, **kwargs: object) -> None:
        raise OSError("No space left on device")

    monkeypatch.setattr(session, "write_wav", boom)
    count, out, _ = _run(tmp_path, ["", "", "q"], prompts=[PROMPTS[0]])
    assert count == 0 and any("No space left" in line for line in out)


def test_wav_format_mismatch_is_caught(tmp_path: Path) -> None:
    capture = FakeCapture(CaptureResult(clean_samples(), (), {**STREAM, "sample_rate": 44100.0}))
    count, out, _ = _run(tmp_path, ["", "", "a"], capture, [PROMPTS[0]])
    text = "\n".join(out)
    assert "QC: ОШИБКА / FAIL" in text and "expected 48000 Hz" in text
    assert count == 1  # a failing QC can still be accepted by the engineer, but is shown


# --- strict prompt loading (M3) --------------------------------------------


def test_load_prompts(tmp_path: Path) -> None:
    prompts = load_prompts(_write_tsv(tmp_path / "p").parent)
    assert [(p.id, p.category) for p in prompts] == [("tg-general-0001", "general")]


def test_load_prompts_empty_directory(tmp_path: Path) -> None:
    assert load_prompts(tmp_path) == []


@pytest.mark.parametrize(
    "row",
    [
        "../evil\tтекст\tgeneral\ts\tl",
        "tg-general-1\tтекст\tgeneral\ts\tl",
        "tg-general-0001\tтекст\tdates\ts\tl",
        "tg-general-0001 \tтекст\tgeneral\ts\tl",
        "tg-general-0001\t текст\tgeneral\ts\tl",
        "tg-general-0001\tтекст\tgeneral\ts",
        "tg-general-0001\tтекст\tgeneral\ts\tl\textra",
        "tg-general-0001\t\tgeneral\ts\tl",
        "tg-general-0001\tтекст\u0007\tgeneral\ts\tl",
        "tg-*-0001\tтекст\t*\ts\tl",
        "   ",
    ],
)
def test_load_prompts_rejects_malformed_rows(tmp_path: Path, row: str) -> None:
    with pytest.raises(SessionError, match="invalid prompt files"):
        load_prompts(_write_tsv(tmp_path / "p", rows=(row,)).parent)


def test_load_prompts_rejects_bad_header_crlf_bom_and_duplicates(tmp_path: Path) -> None:
    directory = tmp_path / "p"
    directory.mkdir()
    (directory / "a.tsv").write_text("id\ttext\n" + ROW + "\n", encoding="utf-8")
    with pytest.raises(SessionError, match="header"):
        load_prompts(directory)
    (directory / "a.tsv").write_bytes((HEADER + "\r\n" + ROW + "\r\n").encode())
    with pytest.raises(SessionError, match="carriage"):
        load_prompts(directory)
    (directory / "a.tsv").write_bytes(b"\xef\xbb\xbf" + (HEADER + "\n" + ROW + "\n").encode())
    with pytest.raises(SessionError, match="header"):
        load_prompts(directory)
    (directory / "a.tsv").write_text(HEADER + "\n" + ROW + "\n", encoding="utf-8")
    _write_tsv(directory, "b.tsv")
    with pytest.raises(SessionError, match="duplicate id"):
        load_prompts(directory)


# --- main ------------------------------------------------------------------


def _main_args(tmp_path: Path, *extra: str) -> list[str]:
    return [
        "--prompts",
        str(tmp_path / "prompts"),
        "--session-dir",
        str(tmp_path / "session"),
        "--speaker",
        "spk1",
        "--session",
        "s01",
        *extra,
    ]


def test_main_builds_manifest_and_passes_device(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_tsv(tmp_path / "prompts")
    devices: list[object] = []
    seen: list[SessionManifest] = []

    def make_capture(device: object = None) -> FakeCapture:
        devices.append(device)
        return FakeCapture()

    def fake_run(
        prompt_list: list[Prompt],
        manifest: SessionManifest,
        directory: Path,
        capture: FakeCapture,
        *,
        thresholds: object = None,
    ) -> int:
        seen.append(manifest)
        session.save_manifest(directory, manifest)
        return 0

    monkeypatch.setattr(cli, "SounddeviceCapture", make_capture)
    monkeypatch.setattr(cli, "run_session", fake_run)
    code = main(_main_args(tmp_path, "--room", "treated booth", "--device", "2"))
    assert code == 0 and devices == [2]
    assert seen[0].room == "treated booth"
    assert seen[0].prompt_fingerprint == session.prompt_fingerprint(
        [("tg-general-0001", "Ман имрӯз ба бозор меравам.")]
    )
    assert session.load_manifest(tmp_path / "session").room == "treated booth"
    main(_main_args(tmp_path, "--device", "USB Interface"))
    assert devices[-1] == "USB Interface"


def test_main_resume_inherits_date_and_equipment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_tsv(tmp_path / "prompts")
    prompts = load_prompts(tmp_path / "prompts")
    session.save_manifest(
        tmp_path / "session",
        make_manifest(prompts, speaker_id="spk1", date="2026-01-01", mic="U87", room="booth"),
    )
    seen: list[SessionManifest] = []
    monkeypatch.setattr(cli, "SounddeviceCapture", lambda device=None: FakeCapture())
    monkeypatch.setattr(
        cli,
        "run_session",
        lambda p, m, d, c, **kw: seen.append(m) or 0,  # type: ignore[func-returns-value]
    )
    assert main(_main_args(tmp_path, "--date", "2030-05-05")) == 0
    assert (seen[0].date, seen[0].mic, seen[0].room) == ("2026-01-01", "U87", "booth")


def test_main_rejects_unsafe_speaker_before_touching_disk(tmp_path: Path) -> None:
    _write_tsv(tmp_path / "prompts")
    args = _main_args(tmp_path)
    args[args.index("spk1")] = "../../evil"
    assert main(args) == 1
    assert not (tmp_path / "session").exists()


def test_main_reports_invalid_prompts(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _write_tsv(tmp_path / "prompts", rows=("bad\trow",))
    assert main(_main_args(tmp_path)) == 1
    assert "invalid prompt files" in capsys.readouterr().err


def test_main_no_prompts(tmp_path: Path) -> None:
    (tmp_path / "prompts").mkdir()
    assert main(_main_args(tmp_path)) == 1


def test_main_reports_missing_capture_extra(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _write_tsv(tmp_path / "prompts")
    monkeypatch.setitem(sys.modules, "sounddevice", None)
    assert main(_main_args(tmp_path)) == 1
    assert "multivoice-recorder[capture]" in capsys.readouterr().err


def test_main_returns_130_on_interrupt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _write_tsv(tmp_path / "prompts")

    def interrupted(*args: object, **kwargs: object) -> int:
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "SounddeviceCapture", lambda device=None: FakeCapture())
    monkeypatch.setattr(cli, "run_session", interrupted)
    assert main(_main_args(tmp_path)) == 130
    assert "Interrupted" in capsys.readouterr().err


def test_main_list_devices(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    class Lister:
        def input_devices(self) -> list[str]:
            return ["1: Mic A [ALSA] 2 in, default 48000 Hz"]

    monkeypatch.setattr(cli, "SounddeviceCapture", lambda device=None: Lister())
    assert main(["--list-devices"]) == 0
    assert "Mic A" in capsys.readouterr().out


def test_main_export_accepted_only(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    session_dir = tmp_path / "session"
    _run(session_dir, ["", "", "r", "", "", "a", "", "", "s"])
    out = tmp_path / "export"
    assert main(["--session-dir", str(session_dir), "--export-accepted", str(out)]) == 0
    assert "Exported 1 accepted takes" in capsys.readouterr().out
    names = sorted(p.name for p in out.iterdir())
    assert "spk_s01_tg-general-0001_take02.wav" in names
    assert "spk_s01_tg-general-0001_take01.wav" not in names
    assert not any("0002" in name for name in names)
    assert main(["--session-dir", str(session_dir), "--export-accepted", str(out)]) == 1


def test_sample_rate_constant_matches_spec() -> None:
    assert SR == session.SAMPLE_RATE == 48000
