"""Reader/producer integration: index, sidecars, splits, and hostile archives.

Archives come from the real ``multivoice_data`` writer (see ``conftest.py``),
so these tests pin the reader to the pipeline's published contract.
"""

import hashlib
import io
import json
import logging
import os
import tarfile
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

pytest.importorskip("torch")

from multivoice_models.errors import DataError
from multivoice_models.flow.config import FlowConfig
from multivoice_models.training import shards as shards_module
from multivoice_models.training.data import (
    FlowDataset,
    ShardSample,
    Utterance,
    UtteranceList,
    load_manifest,
    load_shards,
    write_shard,
)
from multivoice_models.training.shards import (
    ShardRef,
    copy_snapshot,
    extract_shard,
    recover_snapshot,
    resolve_shards,
)
from multivoice_models.training.vocab import SPACE_TOKEN, Vocab
from multivoice_text import Frontend

pytest.importorskip("torch")
pytest.importorskip("soundfile")
pytest.importorskip("multivoice_data")


TRAIN_KEYS = {"a-001", "a-002", "b-001", "b-002"}


def _keys(utterances: list[Utterance]) -> set[str]:
    return {u.key.split("/", 1)[1] for u in utterances}


def _rewrite_index(shard_dir: Path, mutate: Callable[[dict[str, object]], None]) -> None:
    path = shard_dir / "index.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    mutate(data)
    path.write_text(json.dumps(data), encoding="utf-8")


def _make_tar(path: Path, members: list[tuple[str, bytes]]) -> Path:
    with tarfile.open(path, "w", format=tarfile.USTAR_FORMAT) as tar:
        for name, payload in members:
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            tar.addfile(info, io.BytesIO(payload))
    return path


def _sample_members(key: str = "s1") -> list[tuple[str, bytes]]:
    return [
        (f"{key}.flac", b"audio"),
        (f"{key}.json", json.dumps({"text": "Салом", "split": "train"}).encode()),
    ]


def _extract(
    tmp_path: Path, members: list[tuple[str, bytes]]
) -> list[shards_module.ExtractedSample]:
    tar_path = _make_tar(tmp_path / "x.tar", members)
    return extract_shard(ShardRef(tar_path, "x-tag", None), tmp_path / "cache")


# --- B1: the index is the source of truth -------------------------------------------


def test_indexed_archive_reads_only_listed_shards_in_index_order(
    mixed_archive: SimpleNamespace,
) -> None:
    resolved = resolve_shards(mixed_archive.shard_dir)
    assert resolved.indexed
    assert [ref.path.name for ref in resolved.shards] == [
        info.name for info in mixed_archive.index.shards
    ]
    assert {p.name for p in mixed_archive.shard_dir.glob("*.tar")} > {
        ref.path.name for ref in resolved.shards
    }  # stale and unmanaged tars exist but are not read
    loaded = load_shards(mixed_archive.shard_dir, mixed_archive.cache, splits=("train", "dev"))
    assert _keys(loaded) == TRAIN_KEYS | {"c-001", "c-002"}
    assert not any("old-001" in u.key or "zzz-001" in u.key for u in loaded)
    stems = [u.key.split("/")[0] for u in loaded]
    assert stems == sorted(stems)  # shard order follows the index


def test_fingerprint_comes_from_the_index(mixed_archive: SimpleNamespace) -> None:
    loaded = load_shards(mixed_archive.shard_dir, mixed_archive.cache)
    assert loaded.fingerprint is not None
    assert loaded.fingerprint != mixed_archive.index.fingerprint  # also binds shard checksums
    by_index_json = load_shards(mixed_archive.shard_dir / "index.json", mixed_archive.cache)
    assert by_index_json.fingerprint == loaded.fingerprint


def test_index_without_fingerprint_still_identifies_the_data(
    kit: SimpleNamespace, tmp_path: Path
) -> None:
    kit.build_archive(tmp_path / "s", [kit.Spec("k-1", "Салом", "s", "train")], fingerprint=None)
    loaded = load_shards(tmp_path / "s", tmp_path / "c")
    assert loaded.fingerprint is not None


def test_missing_indexed_shard_is_an_error(mixed_archive: SimpleNamespace) -> None:
    (mixed_archive.shard_dir / mixed_archive.index.shards[1].name).unlink()
    with pytest.raises(DataError, match="missing shard"):
        load_shards(mixed_archive.shard_dir, mixed_archive.cache)


def test_modified_indexed_shard_is_an_error(mixed_archive: SimpleNamespace) -> None:
    path = mixed_archive.shard_dir / mixed_archive.index.shards[0].name
    data = bytearray(path.read_bytes())
    data[100] ^= 0xFF  # same size, different content
    path.write_bytes(bytes(data))
    with pytest.raises(DataError, match="sha256 mismatch"):
        load_shards(mixed_archive.shard_dir, mixed_archive.cache)


def test_resized_indexed_shard_is_an_error(mixed_archive: SimpleNamespace) -> None:
    path = mixed_archive.shard_dir / mixed_archive.index.shards[0].name
    path.write_bytes(path.read_bytes() + b"\0" * 512)
    with pytest.raises(DataError, match="size mismatch"):
        load_shards(mixed_archive.shard_dir, mixed_archive.cache)


@pytest.mark.parametrize("damage", ["garbage", "traversal", "backslash", "duplicate", "schema"])
def test_malformed_index_never_falls_back_to_globbing(
    mixed_archive: SimpleNamespace, damage: str
) -> None:
    index_path = mixed_archive.shard_dir / "index.json"

    def mutate(data: dict[str, object]) -> None:
        shards = data["shards"]
        assert isinstance(shards, list)
        if damage == "traversal":
            shards[0]["name"] = "../escape.tar"
        elif damage == "backslash":
            shards[0]["name"] = "sub\\x.tar"
        elif damage == "duplicate":
            shards.append(dict(shards[0]))
        elif damage == "schema":
            data["unexpected"] = 1

    if damage == "garbage":
        index_path.write_text("{not json", encoding="utf-8")
    else:
        _rewrite_index(mixed_archive.shard_dir, mutate)
    assert list(mixed_archive.shard_dir.glob("*.tar"))  # globbing would have found tars
    with pytest.raises(DataError, match="not usable"):
        load_shards(mixed_archive.shard_dir, mixed_archive.cache)


def _read_members(path: Path) -> list[tuple[str, bytes]]:
    with tarfile.open(path) as tar:
        members = []
        for member in tar:
            handle = tar.extractfile(member)
            assert handle is not None
            members.append((member.name, handle.read()))
    return members


def test_archive_sample_count_must_match_the_index(mixed_archive: SimpleNamespace) -> None:
    path = mixed_archive.shard_dir / mixed_archive.index.shards[0].name
    members = _read_members(path)
    first_key = members[0][0].split(".", 1)[0]
    clones = [(name.replace(first_key, "zz-clone", 1), data) for name, data in members[:3]]
    _make_tar(path, members + clones)  # one extra, well-formed sample

    def mutate(data: dict[str, object]) -> None:
        shards = cast(list[dict[str, Any]], data["shards"])
        shards[0]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        shards[0]["size_bytes"] = path.stat().st_size
        data["total_bytes"] = sum(entry["size_bytes"] for entry in shards)

    _rewrite_index(mixed_archive.shard_dir, mutate)
    with pytest.raises(DataError, match="index promises"):
        load_shards(mixed_archive.shard_dir, mixed_archive.cache)


def test_glob_beside_an_index_is_refused(mixed_archive: SimpleNamespace) -> None:
    with pytest.raises(DataError, match=r"glob next to index\.json"):
        load_shards(mixed_archive.shard_dir / "*.tar", mixed_archive.cache, allow_unindexed=True)


def test_unindexed_source_needs_explicit_legacy_mode(
    kit: SimpleNamespace, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    metadata = {"text": "Салом", "speaker": "spk-0", "split": "train"}
    write_shard(
        tmp_path / "legacy" / "train-000.tar",
        [ShardSample("k1", _flac_bytes(kit), ".flac", metadata)],
    )
    with pytest.raises(DataError, match=r"no index\.json"):
        load_shards(tmp_path / "legacy", tmp_path / "cache")
    with caplog.at_level(logging.WARNING):
        loaded = load_shards(tmp_path / "legacy", tmp_path / "cache", allow_unindexed=True)
    assert "unindexed" in caplog.text
    assert loaded.fingerprint is None
    assert loaded[0].speaker == "spk-0"  # legacy 'speaker' key is still read
    by_glob = load_shards(tmp_path / "legacy" / "*.tar", tmp_path / "cache", allow_unindexed=True)
    assert len(by_glob) == 1


def _flac_bytes(kit: SimpleNamespace) -> bytes:
    import soundfile as sf

    buffer = io.BytesIO()
    sf.write(buffer, kit.tone(0), 24000, format="FLAC", subtype="PCM_16")
    return buffer.getvalue()


def test_empty_source_is_an_error(tmp_path: Path) -> None:
    (tmp_path / "empty").mkdir()
    with pytest.raises(DataError, match="no tar shards"):
        load_shards(tmp_path / "empty", tmp_path / "cache", allow_unindexed=True)


# --- B2: producer fields, sidecars, text -> phonemes ----------------------------------


def test_phoneme_sidecar_samples_load(mixed_archive: SimpleNamespace) -> None:
    refs = resolve_shards(mixed_archive.shard_dir).shards
    with tarfile.open(refs[0].path) as tar:
        assert any(name.endswith(".phonemes.txt") for name in tar.getnames())
    samples = extract_shard(refs[0], mixed_archive.cache)
    assert samples
    assert all(sample.has_phoneme_sidecar for sample in samples)


def test_producer_fields_are_preserved(mixed_archive: SimpleNamespace) -> None:
    loaded = load_shards(mixed_archive.shard_dir, mixed_archive.cache, splits=("train", "dev"))
    by_key = {u.key.split("/", 1)[1]: u for u in loaded}
    assert by_key["a-001"].speaker == "spk-a"
    assert by_key["c-002"].speaker == "spk-c"
    assert by_key["a-001"].split == "train"
    assert by_key["c-001"].split == "dev"
    assert by_key["a-001"].text == "салом"  # normalized_text wins over text
    assert by_key["a-001"].audio_path.suffix == ".flac"


def test_training_text_is_rephonemized_with_inference_frontend(
    mixed_archive: SimpleNamespace,
) -> None:
    loaded = load_shards(mixed_archive.shard_dir, mixed_archive.cache)
    config = FlowConfig.tiny()
    vocab, frontend = Vocab.for_language("tg"), Frontend("tg")
    dataset = FlowDataset(loaded, config, vocab, frontend)
    two_words = next(i for i, u in enumerate(loaded) if u.key.endswith("a-002"))
    expected = vocab.encode_text("Ман хубам".lower(), frontend)
    assert list(dataset[two_words].tokens) == expected
    space_id = vocab.encode_phonemes([SPACE_TOKEN])[0]
    assert space_id in dataset[two_words].tokens  # word boundary kept, unlike the sidecar
    assert isinstance(dataset.fingerprint, str)
    assert dataset.keys == [u.key for u in loaded]
    assert dataset.speakers == [u.speaker for u in loaded]


def test_text_is_used_when_there_is_no_normalized_text(
    kit: SimpleNamespace, tmp_path: Path
) -> None:
    metadata = {"text": "Салом", "normalized_text": "", "speaker_id": "s", "split": "train"}
    write_shard(tmp_path / "s" / "a.tar", [ShardSample("k1", _flac_bytes(kit), ".flac", metadata)])
    loaded = load_shards(tmp_path / "s", tmp_path / "c", allow_unindexed=True)
    assert loaded[0].text == "Салом"
    assert loaded[0].speaker == "s"


def test_record_without_any_text_is_an_error(kit: SimpleNamespace, tmp_path: Path) -> None:
    metadata = {"text": "", "normalized_text": "", "speaker_id": "s", "split": "train"}
    write_shard(tmp_path / "s" / "a.tar", [ShardSample("k1", _flac_bytes(kit), ".flac", metadata)])
    with pytest.raises(DataError, match="needs"):
        load_shards(tmp_path / "s", tmp_path / "c", allow_unindexed=True)


def test_manifest_accepts_pipeline_and_simple_formats(
    kit: SimpleNamespace, tmp_path: Path, manifest_writer: Callable[[list[Any]], Path]
) -> None:
    pipeline = load_manifest(manifest_writer(kit.MIXED_SPECS), splits=("train",))
    assert {u.speaker for u in pipeline} == {"spk-a", "spk-b"}
    assert all(u.audio_path.is_file() for u in pipeline)
    assert pipeline.fingerprint is None
    audio = tmp_path / "x.flac"
    audio.write_bytes(_flac_bytes(kit))
    simple = tmp_path / "simple.jsonl"
    simple.write_text(
        json.dumps({"audio": "x.flac", "text": "Салом", "speaker": "old", "split": "train"}) + "\n",
        encoding="utf-8",
    )
    legacy = load_manifest(simple)
    assert legacy[0].speaker == "old"
    assert legacy[0].audio_path == audio


def test_manifest_rejects_conflicting_or_missing_audio_fields(
    kit: SimpleNamespace, tmp_path: Path
) -> None:
    (tmp_path / "x.flac").write_bytes(_flac_bytes(kit))
    for record in (
        {"audio_path": "x.flac", "audio": "y.flac", "text": "a", "split": "train"},
        {"text": "a", "split": "train"},
        {"audio_path": "", "text": "a", "split": "train"},
        {"audio_path": "nope.flac", "text": "a", "split": "train"},
    ):
        path = tmp_path / "bad.jsonl"
        path.write_text(json.dumps(record) + "\n", encoding="utf-8")
        with pytest.raises(DataError):
            load_manifest(path)


# --- B3: split hygiene ---------------------------------------------------------------


def test_train_and_dev_are_disjoint_and_test_is_never_loaded(
    mixed_archive: SimpleNamespace,
) -> None:
    train = load_shards(mixed_archive.shard_dir, mixed_archive.cache, splits=("train",))
    dev = load_shards(mixed_archive.shard_dir, mixed_archive.cache, splits=("dev",))
    assert _keys(train) == TRAIN_KEYS
    assert _keys(dev) == {"c-001", "c-002"}
    assert {u.key for u in train}.isdisjoint({u.key for u in dev})
    assert {u.speaker for u in train}.isdisjoint({u.speaker for u in dev})
    seen = {u.speaker for u in train} | {u.speaker for u in dev}
    assert "spk-d" not in seen
    assert {u.split for u in train} == {"train"}
    assert {u.split for u in dev} == {"dev"}


@pytest.mark.parametrize("request_splits", [("test",), ("train", "test"), ("val",), ()])
def test_forbidden_or_unknown_split_requests_are_refused(
    mixed_archive: SimpleNamespace, request_splits: tuple[str, ...]
) -> None:
    with pytest.raises(DataError):
        load_shards(mixed_archive.shard_dir, mixed_archive.cache, splits=request_splits)
    with pytest.raises(DataError):
        load_manifest(mixed_archive.shard_dir / "absent.jsonl", splits=request_splits)


def test_split_without_matching_samples_is_an_error(kit: SimpleNamespace, tmp_path: Path) -> None:
    kit.build_archive(tmp_path / "s", [kit.Spec("k-1", "Салом", "s", "train")])
    with pytest.raises(DataError, match="no samples for splits"):
        load_shards(tmp_path / "s", tmp_path / "c", splits=("dev",))


def test_manifest_split_filtering(
    kit: SimpleNamespace, manifest_writer: Callable[[list[Any]], Path]
) -> None:
    path = manifest_writer(kit.MIXED_SPECS)
    dev = load_manifest(path, splits=("dev",))
    assert {u.speaker for u in dev} == {"spk-c"}
    with pytest.raises(DataError, match="no records"):
        load_manifest(_only(path, "train"), splits=("dev",))


def _only(manifest: Path, split: str) -> Path:
    lines = [
        line
        for line in manifest.read_text(encoding="utf-8").splitlines()
        if json.loads(line)["split"] == split
    ]
    out = manifest.parent / f"only-{split}.jsonl"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def test_unsplit_records_need_an_explicit_flag(
    kit: SimpleNamespace, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    metadata = {"text": "Салом", "speaker": "s"}
    write_shard(tmp_path / "s" / "a.tar", [ShardSample("k1", _flac_bytes(kit), ".flac", metadata)])
    with pytest.raises(DataError, match="no 'split'"):
        load_shards(tmp_path / "s", tmp_path / "c", allow_unindexed=True)
    with caplog.at_level(logging.WARNING):
        loaded = load_shards(
            tmp_path / "s", tmp_path / "c", allow_unindexed=True, allow_unsplit=True
        )
    assert len(loaded) == 1
    assert "no split" in caplog.text
    assert loaded[0].split is None


def test_invalid_split_value_is_an_error(kit: SimpleNamespace, tmp_path: Path) -> None:
    metadata = {"text": "Салом", "split": "holdout"}
    write_shard(tmp_path / "s" / "a.tar", [ShardSample("k1", _flac_bytes(kit), ".flac", metadata)])
    with pytest.raises(DataError, match="invalid split"):
        load_shards(tmp_path / "s", tmp_path / "c", allow_unindexed=True)


# --- M9: hostile or ambiguous archives ------------------------------------------------


@pytest.mark.parametrize(
    "name",
    ["dir/s1.flac", "../s1.flac", "/abs/s1.flac", "sub\\s1.flac", ".hidden.flac", "s1.mp3", "s1"],
)
def test_unsafe_or_unknown_member_names_are_rejected(tmp_path: Path, name: str) -> None:
    members = [(name, b"x"), *_sample_members("ok")]
    with pytest.raises(DataError):
        _extract(tmp_path, members)


def test_duplicate_members_are_rejected(tmp_path: Path) -> None:
    members = [*_sample_members(), ("s1.flac", b"second")]
    with pytest.raises(DataError, match="duplicate member"):
        _extract(tmp_path, members)


def test_two_audio_formats_for_one_key_are_ambiguous(tmp_path: Path) -> None:
    members = [*_sample_members(), ("s1.wav", b"other")]
    with pytest.raises(DataError, match="both flac and wav"):
        _extract(tmp_path, members)


def test_incomplete_samples_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(DataError, match="needs an audio member"):
        _extract(tmp_path, _sample_members()[:1])
    with pytest.raises(DataError, match="needs an audio member"):
        _extract(tmp_path, _sample_members()[1:])


def test_non_regular_members_are_rejected(tmp_path: Path) -> None:
    path = tmp_path / "links.tar"
    with tarfile.open(path, "w", format=tarfile.USTAR_FORMAT) as tar:
        link = tarfile.TarInfo("s1.flac")
        link.type = tarfile.SYMTYPE
        link.linkname = "/etc/passwd"
        tar.addfile(link)
    with pytest.raises(DataError, match="not a regular file"):
        extract_shard(ShardRef(path, "t", None), tmp_path / "cache")


def test_oversized_members_are_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shards_module, "MAX_AUDIO_BYTES", 4)
    with pytest.raises(DataError, match="limit 4"):
        _extract(tmp_path, _sample_members())
    monkeypatch.setattr(shards_module, "MAX_AUDIO_BYTES", 1024)
    monkeypatch.setattr(shards_module, "MAX_TEXT_BYTES", 8)
    with pytest.raises(DataError, match="limit 8"):
        _extract(tmp_path, _sample_members())


def test_bad_metadata_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(DataError, match="invalid metadata"):
        _extract(tmp_path, [("s1.flac", b"a"), ("s1.json", b"{oops")])
    with pytest.raises(DataError, match="must be a JSON object"):
        _extract(tmp_path, [("s1.flac", b"a"), ("s1.json", b"[1]")])


def test_corrupt_tar_is_a_data_error(tmp_path: Path) -> None:
    path = tmp_path / "bad.tar"
    path.write_bytes(b"this is not a tar archive" * 100)
    with pytest.raises(DataError, match="cannot read tar"):
        extract_shard(ShardRef(path, "t", None), tmp_path / "cache")


@pytest.mark.skipif(not hasattr(os, "symlink"), reason="needs symlinks")
def test_extraction_does_not_follow_cache_symlinks(tmp_path: Path) -> None:
    tar_path = _make_tar(tmp_path / "x.tar", _sample_members())
    cache = tmp_path / "cache"
    victim = tmp_path / "victim.txt"
    victim.write_text("keep me", encoding="utf-8")
    (cache / "tag").mkdir(parents=True)
    (cache / "tag" / "00000000.flac").symlink_to(victim)
    samples = extract_shard(ShardRef(tar_path, "tag", None), cache)
    assert victim.read_text(encoding="utf-8") == "keep me"
    target = samples[0].audio_path
    assert not target.is_symlink()
    assert target.read_bytes() == b"audio"


@pytest.mark.skipif(not hasattr(os, "symlink"), reason="needs symlinks")
def test_symlinked_cache_directory_is_refused(tmp_path: Path) -> None:
    tar_path = _make_tar(tmp_path / "x.tar", _sample_members())
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (tmp_path / "cache").mkdir()
    (tmp_path / "cache" / "tag").symlink_to(elsewhere, target_is_directory=True)
    with pytest.raises(DataError, match="symlink"):
        extract_shard(ShardRef(tar_path, "tag", None), tmp_path / "cache")
    assert not list(elsewhere.iterdir())


def test_shard_reload_reuses_cache_without_mixing_archives(mixed_archive: SimpleNamespace) -> None:
    first = load_shards(mixed_archive.shard_dir, mixed_archive.cache, splits=("train", "dev"))
    second = load_shards(mixed_archive.shard_dir, mixed_archive.cache, splits=("train", "dev"))
    assert [u.key for u in first] == [u.key for u in second]
    assert all(u.audio_path.is_file() for u in second)
    assert isinstance(second, UtteranceList)


def test_wav_archives_from_the_producer_load(kit: SimpleNamespace, tmp_path: Path) -> None:
    kit.build_archive(tmp_path / "w", [kit.Spec("k-1", "Салом", "s", "train")], audio_format="wav")
    loaded = load_shards(tmp_path / "w", tmp_path / "c")
    assert loaded[0].audio_path.suffix == ".wav"


# --- snapshots (notebooks 01-03 move shard sets between local disk and Drive) ------------


def test_copy_snapshot_copies_only_the_index_and_listed_shards(
    tmp_path: Path, mixed_archive: SimpleNamespace
) -> None:
    dest = tmp_path / "drive" / "flow_tg"
    dest.mkdir(parents=True)
    (dest / "obsolete.tar").write_bytes(b"left over from an earlier snapshot")
    copied = copy_snapshot(mixed_archive.shard_dir, dest)
    expected = {"index.json", *(info.name for info in mixed_archive.index.shards)}
    assert {p.name for p in dest.iterdir()} == expected
    assert copied.fingerprint == mixed_archive.index.fingerprint  # producer identity kept
    assert not (dest.parent / "flow_tg.tmp").exists()
    assert not (dest.parent / "flow_tg.old").exists()
    loaded = load_shards(dest, tmp_path / "cache", splits=("train",))
    assert _keys(loaded) == TRAIN_KEYS


def test_copy_snapshot_refuses_a_broken_source_and_keeps_the_destination(
    tmp_path: Path, mixed_archive: SimpleNamespace
) -> None:
    dest = tmp_path / "drive" / "flow_tg"
    copy_snapshot(mixed_archive.shard_dir, dest)
    before = sorted(p.name for p in dest.iterdir())
    (mixed_archive.shard_dir / mixed_archive.index.shards[0].name).unlink()
    with pytest.raises(DataError, match="missing shard"):
        copy_snapshot(mixed_archive.shard_dir, dest)
    assert sorted(p.name for p in dest.iterdir()) == before
    load_shards(dest, tmp_path / "cache")  # the previous snapshot is still intact


def test_copy_snapshot_requires_an_index(tmp_path: Path) -> None:
    (tmp_path / "plain").mkdir()
    (tmp_path / "plain" / "a.tar").write_bytes(b"x")
    with pytest.raises(DataError, match="no index"):
        copy_snapshot(tmp_path / "plain", tmp_path / "out")


# --- dataset identity ------------------------------------------------------------------


def _manifest(
    directory: Path, kit: SimpleNamespace, rows: list[tuple[str, int]], name: str = "m.jsonl"
) -> Path:
    import soundfile as sf

    directory.mkdir(parents=True, exist_ok=True)
    lines = []
    for i, (text, tone_seed) in enumerate(rows):
        sf.write(directory / f"a{i}.flac", kit.tone(tone_seed, 0.6), 24000, subtype="PCM_16")
        lines.append(
            json.dumps(
                {"audio_path": f"a{i}.flac", "text": text, "speaker_id": "s", "split": "train"}
            )
        )
    path = directory / name
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _dataset(manifest: Path) -> FlowDataset:
    return FlowDataset(
        load_manifest(manifest), FlowConfig.tiny(), Vocab.for_language("tg"), Frontend("tg")
    )


def test_dataset_fingerprint_follows_text_and_audio_not_just_lengths(
    tmp_path: Path, kit: SimpleNamespace
) -> None:
    base = _dataset(_manifest(tmp_path / "a", kit, [("Салом", 1), ("Хайр", 2)]))
    same = _dataset(_manifest(tmp_path / "b", kit, [("Салом", 1), ("Хайр", 2)]))
    other_text = _dataset(_manifest(tmp_path / "c", kit, [("Салом", 1), ("Китоб", 2)]))
    other_audio = _dataset(_manifest(tmp_path / "d", kit, [("Салом", 1), ("Хайр", 5)]))
    assert base.lengths == other_text.lengths == other_audio.lengths
    assert base.fingerprint == same.fingerprint
    assert len({base.fingerprint, other_text.fingerprint, other_audio.fingerprint}) == 3


def test_indexed_identity_covers_producer_fingerprint_checksums_and_splits(
    tmp_path: Path, kit: SimpleNamespace
) -> None:
    specs = [kit.Spec("k-1", "Салом", "s", "train"), kit.Spec("k-2", "Хайр", "t", "dev")]
    kit.build_archive(tmp_path / "a", specs, fingerprint="fp-1")
    kit.build_archive(tmp_path / "b", specs, fingerprint="fp-2")
    one = load_shards(tmp_path / "a", tmp_path / "c", splits=("train",)).fingerprint
    two = load_shards(tmp_path / "b", tmp_path / "c", splits=("train",)).fingerprint
    dev = load_shards(tmp_path / "a", tmp_path / "c", splits=("dev",)).fingerprint
    again = load_shards(tmp_path / "a", tmp_path / "c2", splits=("train",)).fingerprint
    assert one == again
    assert len({one, two, dev}) == 3


# --- legacy cache containment -----------------------------------------------------------


@pytest.mark.parametrize("name", ["...tar", "..tar", ".tar", "a b.tar", "-x.tar"])
def test_special_legacy_archive_names_cannot_escape_the_cache(
    tmp_path: Path, kit: SimpleNamespace, name: str
) -> None:
    root = tmp_path / "root"
    cache = root / "cache"
    cache.mkdir(parents=True)
    victim = root / "00000000.flac"
    victim.write_bytes(b"victim")
    metadata = {"text": "Салом", "speaker": "s", "split": "train"}
    write_shard(tmp_path / "src" / name, [ShardSample("k1", _flac_bytes(kit), ".flac", metadata)])
    loaded = load_shards(tmp_path / "src", cache, allow_unindexed=True)
    assert victim.read_bytes() == b"victim"
    assert loaded[0].audio_path.resolve().parent.parent == cache.resolve()
    assert [p.name.startswith("shard-") for p in cache.iterdir()] == [True]


@pytest.mark.parametrize("tag", ["..", ".", "a/b", "../x", "", ".hidden", "a\\b"])
def test_cache_tags_must_be_plain(tmp_path: Path, tag: str) -> None:
    tar_path = _make_tar(tmp_path / "x.tar", _sample_members())
    with pytest.raises(DataError, match="unsafe cache tag"):
        extract_shard(ShardRef(tar_path, tag, None), tmp_path / "cache")


# --- snapshot publication safety ---------------------------------------------------------


def test_copy_snapshot_never_deletes_foreign_tmp_or_old_directories(
    tmp_path: Path, mixed_archive: SimpleNamespace
) -> None:
    drive = tmp_path / "drive"
    drive.mkdir()
    foreign_tmp = drive / "flow_tg.tmp"
    foreign_tmp.mkdir()
    (foreign_tmp / "precious.txt").write_text("mine", encoding="utf-8")
    copy_snapshot(mixed_archive.shard_dir, drive / "flow_tg")
    assert (foreign_tmp / "precious.txt").read_text(encoding="utf-8") == "mine"
    foreign_old = drive / "flow_tg.old"
    foreign_old.mkdir()
    (foreign_old / "precious.txt").write_text("keep", encoding="utf-8")
    before = sorted(p.name for p in (drive / "flow_tg").iterdir())
    with pytest.raises(DataError, match="already exists"):
        copy_snapshot(mixed_archive.shard_dir, drive / "flow_tg")
    assert (foreign_old / "precious.txt").read_text(encoding="utf-8") == "keep"
    assert sorted(p.name for p in (drive / "flow_tg").iterdir()) == before
    assert sorted(p.name for p in drive.iterdir()) == ["flow_tg", "flow_tg.old", "flow_tg.tmp"]


def test_interrupt_between_the_two_renames_is_recovered(
    tmp_path: Path, mixed_archive: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    dest = tmp_path / "drive" / "flow_tg"
    copy_snapshot(mixed_archive.shard_dir, dest)
    old_files = sorted(p.name for p in dest.iterdir())
    real_rename = Path.rename
    calls: list[Path] = []

    def dying_rename(self: Path, target: str | os.PathLike[str]) -> Path:
        calls.append(self)
        if len(calls) == 2:  # the staging -> dest rename: the process "dies" here
            raise KeyboardInterrupt
        return real_rename(self, target)

    monkeypatch.setattr(Path, "rename", dying_rename)
    with pytest.raises(KeyboardInterrupt):
        copy_snapshot(mixed_archive.shard_dir, dest)
    monkeypatch.undo()
    assert not dest.exists()
    assert (dest.parent / "flow_tg.old").is_dir()  # the only good generation survives
    assert recover_snapshot(dest)
    assert sorted(p.name for p in dest.iterdir()) == old_files
    load_shards(dest, tmp_path / "cache")


def test_next_publication_restores_before_replacing(
    tmp_path: Path, mixed_archive: SimpleNamespace
) -> None:
    dest = tmp_path / "drive" / "flow_tg"
    copy_snapshot(mixed_archive.shard_dir, dest)
    dest.rename(dest.with_name("flow_tg.old"))  # state left by a crash between the renames
    copy_snapshot(mixed_archive.shard_dir, dest)
    assert dest.is_dir()
    assert not dest.with_name("flow_tg.old").exists()
    load_shards(dest, tmp_path / "cache")


def test_recover_refuses_a_broken_previous_generation(tmp_path: Path) -> None:
    (tmp_path / "x.old").mkdir()
    (tmp_path / "x.old" / "junk.txt").write_text("not a snapshot", encoding="utf-8")
    with pytest.raises(DataError):
        recover_snapshot(tmp_path / "x")
    assert (tmp_path / "x.old" / "junk.txt").exists()


def test_copy_snapshot_rejects_overlapping_trees(
    tmp_path: Path, mixed_archive: SimpleNamespace
) -> None:
    source = mixed_archive.shard_dir
    for dest in (source, source / "inner", source.parent, source.parent.parent):
        with pytest.raises(DataError, match="overlap"):
            copy_snapshot(source, dest)
    assert not (source / "inner").exists()
    assert (source / "index.json").is_file()
