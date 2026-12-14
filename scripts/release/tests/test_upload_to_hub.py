from pathlib import Path
from typing import Any

import pytest

from scripts.release import upload_to_hub
from scripts.release.upload_to_hub import find_disallowed_files, main, upload_release


def _bundle(tmp_path: Path) -> Path:
    folder = tmp_path / "model"
    folder.mkdir()
    (folder / "model.safetensors").write_bytes(b"weights")
    (folder / "config.json").write_text("{}", encoding="utf-8")
    (folder / "README.md").write_text("# card\n", encoding="utf-8")
    return folder


class _FakeApi:
    def __init__(self, calls: list[tuple[str, dict[str, Any]]], token: str | None = None) -> None:
        self._calls = calls
        calls.append(("init", {"token": token}))

    def create_repo(self, repo_id: str, **kwargs: Any) -> None:
        self._calls.append(("create_repo", {"repo_id": repo_id, **kwargs}))

    def upload_folder(self, **kwargs: Any) -> None:
        self._calls.append(("upload_folder", kwargs))

    def create_tag(self, repo_id: str, **kwargs: Any) -> None:
        self._calls.append(("create_tag", {"repo_id": repo_id, **kwargs}))


def _patch_api(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, dict[str, Any]]]:
    calls: list[tuple[str, dict[str, Any]]] = []

    def factory(token: str | None = None) -> _FakeApi:
        return _FakeApi(calls, token=token)

    monkeypatch.setattr(upload_to_hub, "HfApi", factory)
    return calls


def test_clean_bundle_has_no_disallowed_files(tmp_path: Path) -> None:
    folder = _bundle(tmp_path)
    (folder / "LICENSE").write_text("Apache-2.0\n", encoding="utf-8")
    (folder / "NOTICE").write_text("notice\n", encoding="utf-8")
    (folder / "notes.txt").write_text("notes\n", encoding="utf-8")
    (folder / "config.yaml").write_text("key: value\n", encoding="utf-8")
    assert find_disallowed_files(folder) == []


@pytest.mark.parametrize("suffix", [".pt", ".bin", ".ckpt", ".pkl", ".exe", ".sh", ".yml"])
def test_disallowed_types_detected(tmp_path: Path, suffix: str) -> None:
    folder = _bundle(tmp_path)
    bad = folder / f"model{suffix}"
    bad.write_bytes(b"payload")
    assert find_disallowed_files(folder) == [bad]


def test_upload_refuses_disallowed_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = _bundle(tmp_path)
    (folder / "model.pt").write_bytes(b"pickle")

    def exploding_factory(token: str | None = None) -> Any:
        raise AssertionError("HfApi must not be constructed for a non-compliant bundle")

    monkeypatch.setattr(upload_to_hub, "HfApi", exploding_factory)
    with pytest.raises(ValueError, match="not allowed"):
        upload_release(folder, "multivoice/multivoice-flow-tg", "model-v0.1.0", "token")


def test_upload_calls_hub_api(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _patch_api(monkeypatch)
    folder = _bundle(tmp_path)
    upload_release(folder, "multivoice/multivoice-flow-tg", "model-v0.1.0", "token")
    names = [name for name, _ in calls]
    assert names == ["init", "create_repo", "upload_folder", "create_tag"]
    assert calls[1][1]["repo_id"] == "multivoice/multivoice-flow-tg"
    assert calls[2][1]["folder_path"] == str(folder)
    assert calls[3][1]["tag"] == "model-v0.1.0"


def test_main_requires_token(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HF_TOKEN", raising=False)
    folder = _bundle(tmp_path)
    code = main(["--folder", str(folder), "--repo-id", "multivoice/x", "--tag", "model-v0.1.0"])
    assert code == 1


def test_main_success(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_api(monkeypatch)
    monkeypatch.setenv("HF_TOKEN", "token")
    folder = _bundle(tmp_path)
    code = main(["--folder", str(folder), "--repo-id", "multivoice/x", "--tag", "model-v0.1.0"])
    assert code == 0


def test_main_rejects_bad_bundle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_api(monkeypatch)
    monkeypatch.setenv("HF_TOKEN", "token")
    folder = _bundle(tmp_path)
    (folder / "model.bin").write_bytes(b"pickle")
    code = main(["--folder", str(folder), "--repo-id", "multivoice/x", "--tag", "model-v0.1.0"])
    assert code == 1
