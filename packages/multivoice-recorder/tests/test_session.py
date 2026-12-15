import json
import os
import socket
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from recorder_helpers import PROMPTS, SR, clean_samples, make_manifest

from multivoice_recorder import session
from multivoice_recorder.errors import InvalidAudioError, SessionError
from multivoice_recorder.session import SessionManifest, take_name

MANIFEST = make_manifest()
TID = "tg-general-0001"


def _publish_take(directory: Path, prompt_id: str = TID, text: str | None = None) -> str:
    """Write a complete take (WAV + sidecar) the way the recorder does."""
    number, wav, sidecar = session.reserve_take(directory, "spk", "s01", prompt_id)
    facts = session.write_wav(wav, clean_samples(), SR)
    texts = {p.id: p.text for p in PROMPTS}
    session.write_sidecar(
        sidecar,
        {
            "prompt_id": prompt_id,
            "prompt_text": text or texts[prompt_id],
            "take": number,
            "wav": facts,
        },
    )
    return wav.name


# --- names and identifiers (M3) -------------------------------------------


def test_take_name() -> None:
    assert take_name("spk1", "s01", TID, 1) == "spk1_s01_tg-general-0001_take01.wav"
    assert take_name("spk1", "s01", "tg-dates_times-0007", 12).endswith("_take12.wav")


def test_take_name_invalid_number() -> None:
    with pytest.raises(SessionError):
        take_name("spk1", "s01", TID, 0)


@pytest.mark.parametrize(
    "label", ["", "../x", "a/b", "a\\b", "a_b", "a*", "a b", "-x", "x" * 33, "é"]
)
def test_unsafe_labels_are_rejected(label: str) -> None:
    with pytest.raises(SessionError):
        take_name(label, "s01", TID, 1)
    with pytest.raises(SessionError):
        take_name("spk", label, TID, 1)


@pytest.mark.parametrize(
    "prompt_id",
    ["", "../tg-general-0001", "tg-general-1", "tg-general-0001\n", "tg-*-0001", "x-general-0001"],
)
def test_unsafe_prompt_ids_are_rejected(prompt_id: str) -> None:
    with pytest.raises(SessionError):
        take_name("spk", "s01", prompt_id, 1)


def test_safe_path_containment(tmp_path: Path) -> None:
    assert session.safe_path(tmp_path, "a.wav") == tmp_path / "a.wav"
    for bad in ["../a.wav", "sub/a.wav", "", "..", "a\\b.wav"]:
        with pytest.raises(SessionError):
            session.safe_path(tmp_path, bad)


def test_safe_path_rejects_symlink_escape(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    inside = tmp_path / "session"
    inside.mkdir()
    (inside / "link.wav").symlink_to(outside / "x.wav")
    with pytest.raises(SessionError):
        session.safe_path(inside, "link.wav")


def test_manifest_validates_identity_and_date() -> None:
    with pytest.raises(SessionError):
        make_manifest(speaker_id="../evil")
    with pytest.raises(SessionError):
        make_manifest(date="15.12.2026")
    with pytest.raises(SessionError):
        make_manifest(prompt_fingerprint="")


# --- manifest and progress (M1, M2) ---------------------------------------


def test_manifest_round_trip(tmp_path: Path) -> None:
    session.save_manifest(tmp_path, MANIFEST)
    assert session.load_manifest(tmp_path) == MANIFEST


def test_load_manifest_missing(tmp_path: Path) -> None:
    with pytest.raises(SessionError):
        session.load_manifest(tmp_path)


def test_load_manifest_rejects_unknown_and_unsafe(tmp_path: Path) -> None:
    session.save_manifest(tmp_path, MANIFEST)
    path = session.manifest_path(tmp_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**data, "extra": 1}), encoding="utf-8")
    with pytest.raises(SessionError, match="unknown"):
        session.load_manifest(tmp_path)
    path.write_text(json.dumps({**data, "speaker_id": "../x"}), encoding="utf-8")
    with pytest.raises(SessionError):
        session.load_manifest(tmp_path)
    del data["prompt_fingerprint"]
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(SessionError):
        session.load_manifest(tmp_path)


def test_progress_round_trip(tmp_path: Path) -> None:
    accepted = {TID: "spk_s01_tg-general-0001_take01.wav"}
    session.save_progress(tmp_path, accepted)
    assert session.load_progress(tmp_path) == accepted


def test_progress_empty(tmp_path: Path) -> None:
    assert session.load_progress(tmp_path) == {}


def test_progress_rejects_unsafe_entries(tmp_path: Path) -> None:
    session.progress_path(tmp_path).write_text(
        json.dumps({"accepted": {TID: "../../etc/passwd"}}), encoding="utf-8"
    )
    with pytest.raises(SessionError):
        session.load_progress(tmp_path)
    session.progress_path(tmp_path).write_text(
        json.dumps({"accepted": {"../x": "a.wav"}}), encoding="utf-8"
    )
    with pytest.raises(SessionError):
        session.load_progress(tmp_path)


def test_interrupted_write_keeps_old_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    old = {TID: "spk_s01_tg-general-0001_take01.wav"}
    session.save_progress(tmp_path, old)

    def boom(src: object, dst: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError, match="disk full"):
        session.save_progress(tmp_path, {})
    monkeypatch.undo()
    assert session.load_progress(tmp_path) == old
    assert not list(tmp_path.glob(".tmp-*"))


def test_stale_temp_files_are_removed(tmp_path: Path) -> None:
    (tmp_path / ".tmp-abc.wav").write_bytes(b"x")
    (tmp_path / "keep.wav").write_bytes(b"x")
    assert session.remove_stale_temp_files(tmp_path) == 1
    assert (tmp_path / "keep.wav").exists()


def test_check_resume_identity() -> None:
    session.check_resume_identity(
        MANIFEST, make_manifest(mic="other", room="other", date="2027-01-01")
    )
    for override in (
        {"speaker_id": "other"},
        {"session_id": "s02"},
        {"prompt_set_version": "v2"},
        {"prompt_fingerprint": "0" * 64},
    ):
        with pytest.raises(SessionError, match="cannot resume"):
            session.check_resume_identity(MANIFEST, make_manifest(**override))


def test_prompt_fingerprint_is_order_independent_and_text_sensitive() -> None:
    pairs = [(p.id, p.text) for p in PROMPTS]
    assert session.prompt_fingerprint(pairs) == session.prompt_fingerprint(reversed(pairs))
    changed = [(pairs[0][0], pairs[0][1] + "."), pairs[1]]
    assert session.prompt_fingerprint(changed) != session.prompt_fingerprint(pairs)


# --- take allocation (M2) --------------------------------------------------


def test_next_take_number_counts_wav_and_orphan_sidecars(tmp_path: Path) -> None:
    assert session.next_take_number(tmp_path, "spk", "s01", TID) == 1
    (tmp_path / "spk_s01_tg-general-0001_take01.wav").write_bytes(b"")
    (tmp_path / "spk_s01_tg-general-0001_take03.json").write_text("{}")  # orphan sidecar
    (tmp_path / "spk_s01_tg-general-0001_take09x.wav").write_bytes(b"")  # not a take
    (tmp_path / "spk_s01_tg-general-0002_take08.wav").write_bytes(b"")  # other prompt
    assert session.next_take_number(tmp_path, "spk", "s01", TID) == 4


def test_reserve_take_is_exclusive(tmp_path: Path) -> None:
    n1, wav1, js1 = session.reserve_take(tmp_path, "spk", "s01", TID)
    n2, wav2, _ = session.reserve_take(tmp_path, "spk", "s01", TID)
    assert (n1, n2) == (1, 2)
    assert wav1.exists() and js1.exists() and wav2 != wav1


def test_reserve_take_skips_orphans_without_touching_them(tmp_path: Path) -> None:
    orphan = tmp_path / "spk_s01_tg-general-0001_take01.json"
    orphan.write_text('{"keep": true}')
    number, wav, _ = session.reserve_take(tmp_path, "spk", "s01", TID)
    assert number == 2
    assert json.loads(orphan.read_text()) == {"keep": True}
    assert wav.name.endswith("take02.wav")


def test_reserve_take_races_resolve_to_distinct_numbers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Another writer grabs take01 right after we compute the next number.
    real = session.next_take_number

    def racing(*args: object, **kwargs: object) -> int:
        number = real(*args, **kwargs)  # type: ignore[arg-type]
        (tmp_path / "spk_s01_tg-general-0001_take01.json").write_text("{}")
        return number

    monkeypatch.setattr(session, "next_take_number", racing)
    number, _, _ = session.reserve_take(tmp_path, "spk", "s01", TID)
    assert number == 2


def test_write_sidecar_rejects_nan(tmp_path: Path) -> None:
    path = tmp_path / "t.json"
    with pytest.raises(SessionError):
        session.write_sidecar(path, {"x": float("nan")})
    assert not path.exists()
    session.write_sidecar(path, {"prompt_id": TID, "take": 1})
    assert json.loads(path.read_text(encoding="utf-8"))["take"] == 1


# --- WAV (B1, M5, M7) ------------------------------------------------------


def test_write_wav_is_pcm24_and_verified(tmp_path: Path) -> None:
    path = tmp_path / "t.wav"
    facts = session.write_wav(path, clean_samples(), SR)
    info = sf.info(path)
    assert (info.format, info.subtype, info.samplerate, info.channels) == ("WAV", "PCM_24", SR, 1)
    assert facts["subtype"] == "PCM_24"
    assert facts["frames"] == clean_samples().size
    assert facts["sha256"] == session.file_sha256(path)
    assert not list(tmp_path.glob(".tmp-*"))


def test_write_wav_rejects_bad_samples_without_touching_target(tmp_path: Path) -> None:
    path = tmp_path / "t.wav"
    path.write_bytes(b"old")
    bad = clean_samples()
    bad[5] = np.nan
    with pytest.raises(InvalidAudioError):
        session.write_wav(path, bad, SR)
    with pytest.raises(InvalidAudioError):
        session.write_wav(path, np.zeros(0), SR)
    assert path.read_bytes() == b"old"
    assert not list(tmp_path.glob(".tmp-*"))


def test_write_wav_failure_leaves_target_and_no_temp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "t.wav"
    path.write_bytes(b"old")

    def boom(*args: object, **kwargs: object) -> None:
        raise OSError("no space left on device")

    monkeypatch.setattr(sf, "write", boom)
    with pytest.raises(OSError, match="no space"):
        session.write_wav(path, clean_samples(), SR)
    assert path.read_bytes() == b"old"
    assert not list(tmp_path.glob(".tmp-*"))


def test_verify_wav_detects_wrong_subtype_rate_channels(tmp_path: Path) -> None:
    path = tmp_path / "t.wav"
    sf.write(path, clean_samples(), SR, subtype="PCM_16")
    with pytest.raises(SessionError, match="subtype PCM_16"):
        session.verify_wav(path, SR, 1)
    session.write_wav(path, clean_samples(), 44100)
    with pytest.raises(SessionError, match="rate 44100"):
        session.verify_wav(path, SR, 1)
    with pytest.raises(SessionError, match="channels 1"):
        session.verify_wav(path, 44100, 2)
    with pytest.raises(SessionError, match="cannot read"):
        session.verify_wav(tmp_path / "missing.wav", SR, 1)


def test_wav_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "t.wav"
    session.write_wav(path, clean_samples(), SR)
    data, rate = session.read_wav(path)
    assert rate == SR
    assert np.max(np.abs(data - clean_samples())) < 1e-6


# --- lock (M2) -------------------------------------------------------------


def test_lock_blocks_second_holder_and_releases(tmp_path: Path) -> None:
    with (
        session.session_lock(tmp_path),
        pytest.raises(SessionError, match="in use"),
        session.session_lock(tmp_path),
    ):
        pass
    with session.session_lock(tmp_path):
        pass
    assert not (tmp_path / session.LOCK_NAME).exists()


@pytest.mark.skipif(os.name != "posix", reason="pid probing is POSIX-only")
def test_stale_lock_of_dead_process_is_taken_over(tmp_path: Path) -> None:
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait()
    lock = tmp_path / session.LOCK_NAME
    lock.write_text(json.dumps({"pid": child.pid, "host": socket.gethostname()}))
    with session.session_lock(tmp_path):
        pass


def test_lock_of_other_host_is_respected(tmp_path: Path) -> None:
    (tmp_path / session.LOCK_NAME).write_text(json.dumps({"pid": 1, "host": "elsewhere"}))
    with pytest.raises(SessionError), session.session_lock(tmp_path):
        pass


# --- resume verification and export (M1) -----------------------------------


def _accepted(directory: Path) -> dict[str, str]:
    return {TID: _publish_take(directory)}


def test_verify_accepted_ok(tmp_path: Path) -> None:
    accepted = _accepted(tmp_path)
    texts = {p.id: p.text for p in PROMPTS}
    session.verify_accepted(tmp_path, MANIFEST, accepted, texts)


def test_verify_accepted_detects_problems(tmp_path: Path) -> None:
    accepted = _accepted(tmp_path)
    texts = {p.id: p.text for p in PROMPTS}
    wav = tmp_path / accepted[TID]
    sidecar = session.sidecar_path(wav)

    with pytest.raises(SessionError, match="no longer in the prompt set"):
        session.verify_accepted(tmp_path, MANIFEST, accepted, {})
    with pytest.raises(SessionError, match="differs from the current prompt"):
        session.verify_accepted(tmp_path, MANIFEST, accepted, {**texts, TID: "Дигар матн."})
    with pytest.raises(SessionError, match="not a take of this prompt"):
        session.verify_accepted(
            tmp_path, MANIFEST, {TID: "spk_s01_tg-general-0002_take01.wav"}, texts
        )
    sidecar_bytes = sidecar.read_bytes()
    sidecar.unlink()
    with pytest.raises(SessionError, match=r"sidecar .* missing"):
        session.verify_accepted(tmp_path, MANIFEST, accepted, texts)
    sidecar.write_bytes(sidecar_bytes)
    wav.unlink()
    with pytest.raises(SessionError, match="is missing"):
        session.verify_accepted(tmp_path, MANIFEST, accepted, texts)


def test_export_accepted_copies_only_accepted(tmp_path: Path) -> None:
    src = tmp_path / "src"
    session.save_manifest(src, MANIFEST)
    rejected = _publish_take(src)
    good = _publish_take(src)
    session.save_progress(src, {TID: good})
    dest = tmp_path / "out"
    assert session.export_accepted(src, dest) == 1
    names = sorted(p.name for p in dest.iterdir())
    assert good in names and session.sidecar_path(Path(good)).name in names
    assert rejected not in names
    assert "session.json" in names and "progress.json" in names
    with pytest.raises(SessionError, match="not empty"):
        session.export_accepted(src, dest)


def test_export_detects_modified_wav(tmp_path: Path) -> None:
    src = tmp_path / "src"
    session.save_manifest(src, MANIFEST)
    name = _publish_take(src)
    session.save_progress(src, {TID: name})
    with (src / name).open("ab") as handle:
        handle.write(b"tamper")
    with pytest.raises(SessionError, match="hash"):
        session.export_accepted(src, tmp_path / "out")


def test_manifest_dataclass_is_frozen() -> None:
    assert isinstance(MANIFEST, SessionManifest)
    with pytest.raises(AttributeError):
        MANIFEST.speaker_id = "x"  # type: ignore[misc]
