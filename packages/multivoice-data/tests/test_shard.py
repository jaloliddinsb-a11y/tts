import hashlib
import io
import json
import tarfile

import numpy as np
import pytest
import soundfile as sf

from multivoice_data.errors import DataError, ShardError
from multivoice_data.shard import (
    ShardIndex,
    ShardInfo,
    ShardSample,
    read_index,
    read_shard,
    reconcile_shards,
    verify_index_complete,
    verify_shards,
    write_shards,
)

SR = 16000


def make_samples(burst, count=3):
    return [
        ShardSample(
            key=f"utt-{i:04d}",
            audio=burst(0.5, seed=i),
            sample_rate=SR,
            metadata={"text": "салом", "index": i},
            phonemes="s a l o m" if i % 2 == 0 else None,
        )
        for i in range(count)
    ]


class TestWriteRead:
    def test_round_trip_flac(self, burst, tmp_path):
        samples = make_samples(burst)
        index = write_shards(samples, tmp_path / "shards", max_shard_count=2)
        assert len(index.shards) == 2
        assert index.num_samples == 3
        recovered = []
        for info in index.shards:
            recovered.extend(read_shard(tmp_path / "shards" / info.name))
        assert [s.key for s in recovered] == [s.key for s in samples]
        for original, back in zip(samples, recovered, strict=True):
            np.testing.assert_allclose(back.audio, original.audio, atol=1e-4)
            assert back.sample_rate == original.sample_rate
            assert back.metadata == original.metadata
            assert back.phonemes == original.phonemes

    def test_round_trip_wav(self, burst, tmp_path):
        samples = make_samples(burst, count=1)
        index = write_shards(samples, tmp_path / "shards", audio_format="wav")
        back = list(read_shard(tmp_path / "shards" / index.shards[0].name))
        assert len(back) == 1
        np.testing.assert_allclose(back[0].audio, samples[0].audio, atol=1e-4)

    def test_checksums_and_totals(self, burst, tmp_path):
        out = tmp_path / "shards"
        index = write_shards(make_samples(burst), out, max_shard_count=2)
        assert index.total_bytes == sum(i.size_bytes for i in index.shards)
        for info in index.shards:
            path = out / info.name
            assert hashlib.sha256(path.read_bytes()).hexdigest() == info.sha256
            assert path.stat().st_size == info.size_bytes
        verify_shards(out / "index.json")

    def test_tampered_shard_fails_verification(self, burst, tmp_path):
        out = tmp_path / "shards"
        index = write_shards(make_samples(burst), out)
        path = out / index.shards[0].name
        data = bytearray(path.read_bytes())
        data[len(data) // 2] ^= 0xFF
        path.write_bytes(bytes(data))
        with pytest.raises(ShardError):
            verify_shards(out / "index.json")

    def test_missing_shard_fails_verification(self, burst, tmp_path):
        out = tmp_path / "shards"
        index = write_shards(make_samples(burst), out)
        (out / index.shards[0].name).unlink()
        with pytest.raises(ShardError):
            verify_shards(out / "index.json")

    def test_deterministic_bytes(self, burst, tmp_path):
        samples = make_samples(burst)
        first = write_shards(samples, tmp_path / "a", max_shard_count=2)
        second = write_shards(
            sorted(samples, key=lambda s: s.key), tmp_path / "b", max_shard_count=2
        )
        assert first == second
        for info_a, info_b in zip(first.shards, second.shards, strict=True):
            bytes_a = (tmp_path / "a" / info_a.name).read_bytes()
            bytes_b = (tmp_path / "b" / info_b.name).read_bytes()
            assert bytes_a == bytes_b

    def test_unsorted_samples_raise(self, burst, tmp_path):
        samples = list(reversed(make_samples(burst)))
        with pytest.raises(ShardError):
            write_shards(samples, tmp_path / "shards")

    def test_rebuild_removes_obsolete_managed_shards(self, burst, tmp_path):
        out = tmp_path / "shards"
        first = write_shards(make_samples(burst, count=3), out, max_shard_count=2)
        assert len(first.shards) == 2
        unmanaged = out / "notes.txt"
        unmanaged.write_text("keep me", encoding="utf-8")
        second = write_shards(make_samples(burst, count=1), out, max_shard_count=2)
        assert len(second.shards) == 1
        assert not (out / first.shards[1].name).exists()
        assert (out / second.shards[0].name).is_file()
        assert unmanaged.read_text(encoding="utf-8") == "keep me"
        verify_shards(out / "index.json")

    def test_fingerprint_recorded(self, burst, tmp_path):
        write_shards(make_samples(burst), tmp_path / "shards", fingerprint="fp123")
        assert read_index(tmp_path / "shards" / "index.json").fingerprint == "fp123"

    def test_size_cap_rotates_shards(self, burst, tmp_path):
        index = write_shards(make_samples(burst), tmp_path / "shards", max_shard_mb=0.005)
        assert len(index.shards) == 3

    def test_manifest_hash_recorded(self, burst, tmp_path):
        write_shards(make_samples(burst), tmp_path / "shards", manifest_sha256="abc123")
        assert read_index(tmp_path / "shards" / "index.json").manifest_sha256 == "abc123"


class TestValidation:
    @pytest.mark.parametrize("key", ["a.b", "a/b", "a\\b", ""])
    def test_invalid_keys(self, key, burst, tmp_path):
        sample = ShardSample(key=key, audio=burst(0.1), sample_rate=SR, metadata={})
        with pytest.raises(ShardError):
            write_shards([sample], tmp_path / "shards")

    def test_duplicate_keys(self, burst, tmp_path):
        samples = make_samples(burst, count=1) * 2
        with pytest.raises(ShardError):
            write_shards(samples, tmp_path / "shards")

    def test_invalid_format(self, burst, tmp_path):
        with pytest.raises(DataError):
            write_shards(make_samples(burst), tmp_path / "shards", audio_format="mp3")

    def test_no_caps(self, burst, tmp_path):
        with pytest.raises(DataError):
            write_shards(
                make_samples(burst), tmp_path / "shards", max_shard_mb=None, max_shard_count=None
            )

    def test_invalid_index_json(self, tmp_path):
        path = tmp_path / "index.json"
        path.write_text("{bad", encoding="utf-8")
        with pytest.raises(ShardError):
            read_index(path)

    def test_invalid_index_schema(self, tmp_path):
        path = tmp_path / "index.json"
        path.write_text(json.dumps({"shards": []}), encoding="utf-8")
        with pytest.raises(ShardError):
            read_index(path)

    def test_empty_samples(self, tmp_path):
        index = write_shards([], tmp_path / "shards")
        assert index.num_samples == 0
        assert index.shards == ()
        verify_shards(tmp_path / "shards" / "index.json")


def _flac_bytes():
    buf = io.BytesIO()
    sf.write(buf, np.zeros(100, dtype=np.float64), SR, format="FLAC", subtype="PCM_16")
    return buf.getvalue()


def _write_tar(path, members):
    with tarfile.open(path, "w") as tar:
        for name, data in members:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))


class TestReaderRobustness:
    def test_duplicate_member_rejected(self, tmp_path):
        path = tmp_path / "dup.tar"
        flac = _flac_bytes()
        _write_tar(path, [("a.flac", flac), ("a.json", b"{}"), ("a.flac", flac)])
        with pytest.raises(ShardError, match="duplicate"):
            list(read_shard(path))

    def test_ambiguous_audio_rejected(self, tmp_path):
        path = tmp_path / "amb.tar"
        _write_tar(path, [("a.flac", _flac_bytes()), ("a.wav", b""), ("a.json", b"{}")])
        with pytest.raises(ShardError, match="both flac and wav"):
            list(read_shard(path))

    def test_corrupt_audio_wrapped(self, tmp_path):
        path = tmp_path / "bad.tar"
        _write_tar(path, [("a.flac", b"not flac"), ("a.json", b"{}")])
        with pytest.raises(ShardError, match="cannot decode audio"):
            list(read_shard(path))

    def test_invalid_metadata_wrapped(self, tmp_path):
        path = tmp_path / "badmeta.tar"
        _write_tar(path, [("a.flac", _flac_bytes()), ("a.json", b"{bad")])
        with pytest.raises(ShardError, match="invalid metadata"):
            list(read_shard(path))

    def test_non_object_metadata_rejected(self, tmp_path):
        path = tmp_path / "arr.tar"
        _write_tar(path, [("a.flac", _flac_bytes()), ("a.json", b"[]")])
        with pytest.raises(ShardError, match="JSON object"):
            list(read_shard(path))


class TestReconcile:
    def test_legacy_index_without_fingerprint_is_cleaned(self, burst, tmp_path):
        out = tmp_path / "shards"
        first = write_shards(make_samples(burst, count=3), out, max_shard_count=1)
        assert len(first.shards) == 3
        legacy = json.loads((out / "index.json").read_text(encoding="utf-8"))
        del legacy["fingerprint"]
        (out / "index.json").write_text(json.dumps(legacy), encoding="utf-8")
        with pytest.raises(ShardError):
            read_index(out / "index.json")
        second = write_shards(make_samples(burst, count=1), out, max_shard_count=1)
        assert {p.name for p in out.glob("*.tar")} == {second.shards[0].name}

    def test_unreadable_index_is_cleaned(self, burst, tmp_path):
        out = tmp_path / "shards"
        write_shards(make_samples(burst, count=3), out, max_shard_count=1)
        (out / "index.json").write_text("not json", encoding="utf-8")
        second = write_shards(make_samples(burst, count=1), out, max_shard_count=1)
        assert {p.name for p in out.glob("*.tar")} == {second.shards[0].name}

    def test_malicious_index_path_ignored(self, burst, tmp_path):
        out = tmp_path / "shards"
        write_shards(make_samples(burst, count=2), out, max_shard_count=1)
        victim = tmp_path / "victim.tar"
        victim.write_text("precious", encoding="utf-8")
        inside = out / "notes.tar"
        inside.write_text("mine", encoding="utf-8")
        index = json.loads((out / "index.json").read_text(encoding="utf-8"))
        index["shards"][0]["name"] = "../victim.tar"
        (out / "index.json").write_text(json.dumps(index), encoding="utf-8")
        with pytest.raises(ShardError, match="basename"):
            read_index(out / "index.json")
        write_shards(make_samples(burst, count=1), out, max_shard_count=1)
        assert victim.read_text(encoding="utf-8") == "precious"
        assert inside.read_text(encoding="utf-8") == "mine"

    def test_symlinked_managed_name_not_followed(self, burst, tmp_path):
        out = tmp_path / "shards"
        write_shards(make_samples(burst, count=1), out, max_shard_count=1)
        target = tmp_path / "outside.tar"
        target.write_text("precious", encoding="utf-8")
        link = out / "shard-00009.tar"
        link.symlink_to(target)
        index = read_index(out / "index.json")
        assert reconcile_shards(out, index) == []
        assert target.read_text(encoding="utf-8") == "precious"

    def test_interrupted_publication_is_repaired(self, burst, tmp_path):
        out = tmp_path / "shards"
        write_shards(make_samples(burst, count=3), out, max_shard_count=1)
        index = write_shards(make_samples(burst, count=1), out, max_shard_count=1)
        # Simulate a crash after the index commit but before cleanup.
        stale = out / "shard-00001.tar"
        stale.write_bytes(b"withdrawn recording")
        assert reconcile_shards(out, index) == ["shard-00001.tar"]
        assert {p.name for p in out.glob("*.tar")} == {i.name for i in index.shards}
        assert reconcile_shards(out, index) == []


class TestPrefixChangeAndCompleteness:
    def test_prefix_change_retires_old_archives(self, burst, tmp_path):
        out = tmp_path / "shards"
        old = write_shards(make_samples(burst, count=3), out, prefix="train", max_shard_count=1)
        unmanaged = out / "notes-00001.tar"
        unmanaged.write_bytes(b"mine")
        new = write_shards(make_samples(burst, count=2), out, prefix="shard", max_shard_count=1)
        assert all(info.name.startswith("train-") for info in old.shards)
        assert {p.name for p in out.glob("*.tar")} == {i.name for i in new.shards} | {
            "notes-00001.tar"
        }
        assert unmanaged.read_bytes() == b"mine"

    def test_reconcile_uses_previous_inventory_safely(self, burst, tmp_path):
        out = tmp_path / "shards"
        old = write_shards(make_samples(burst, count=2), out, prefix="train", max_shard_count=1)
        left_behind = (out / "train-00000.tar").read_bytes()
        new = write_shards(make_samples(burst, count=1), out, prefix="shard", max_shard_count=1)
        # Simulate an interrupted cleanup that left a genuine old archive.
        (out / "train-00000.tar").write_bytes(left_behind)
        outside = tmp_path / "outside.tar"
        outside.write_bytes(b"precious")
        link = out / "train-00001.tar"
        link.symlink_to(outside)
        assert reconcile_shards(out, new, "shard", previous=old) == ["train-00000.tar"]
        assert outside.read_bytes() == b"precious"
        assert link.is_symlink()

    def _keys(self, burst, count):
        return {s.key for s in make_samples(burst, count=count)}

    def test_previous_index_cannot_delete_foreign_archive(self, burst, tmp_path, caplog):
        out = tmp_path / "shards"
        old = write_shards(make_samples(burst, count=1), out, prefix="train", max_shard_count=1)
        new = write_shards(make_samples(burst, count=1), out, prefix="shard", max_shard_count=1)
        foreign = out / "notes-00001.tar"
        foreign.write_bytes(b"someone else's archive")
        for entry in (
            ShardInfo("notes-00001.tar", "0" * 64, foreign.stat().st_size, 1),
            ShardInfo("notes-00001.tar", old.shards[0].sha256, old.shards[0].size_bytes, 1),
        ):
            forged = ShardIndex((entry,), 1, entry.size_bytes)
            with caplog.at_level("WARNING"):
                assert reconcile_shards(out, new, "shard", previous=forged) == []
            assert foreign.read_bytes() == b"someone else's archive"
            assert "notes-00001.tar" in caplog.text

    def test_complete_index_verifies(self, burst, tmp_path):
        out = tmp_path / "shards"
        write_shards(make_samples(burst, count=3), out, max_shard_count=1)
        verify_index_complete(out / "index.json", self._keys(burst, 3))

    def test_dropped_shard_entry_is_rejected(self, burst, tmp_path):
        out = tmp_path / "shards"
        write_shards(make_samples(burst, count=3), out, max_shard_count=1, fingerprint="fp")
        data = json.loads((out / "index.json").read_text(encoding="utf-8"))
        dropped = data["shards"].pop()
        data["num_samples"] -= dropped["num_samples"]
        data["total_bytes"] -= dropped["size_bytes"]
        (out / "index.json").write_text(json.dumps(data), encoding="utf-8")
        with pytest.raises(ShardError, match="expected"):
            verify_index_complete(out / "index.json", self._keys(burst, 3))

    def test_inconsistent_totals_are_rejected(self, burst, tmp_path):
        out = tmp_path / "shards"
        write_shards(make_samples(burst, count=2), out, max_shard_count=1)
        data = json.loads((out / "index.json").read_text(encoding="utf-8"))
        data["shards"].pop()
        (out / "index.json").write_text(json.dumps(data), encoding="utf-8")
        with pytest.raises(ShardError, match="does not match"):
            read_index(out / "index.json")

    def test_wrong_samples_in_shard_are_rejected(self, burst, tmp_path):
        out = tmp_path / "shards"
        write_shards(make_samples(burst, count=2), out, max_shard_count=1)
        with pytest.raises(ShardError, match="unexpected"):
            verify_index_complete(out / "index.json", {"utt-0000", "zzz"})
