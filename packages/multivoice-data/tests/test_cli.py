import json
import weakref

import numpy as np
import pytest
import soundfile as sf

from multivoice_audio import approximate_loudness_lufs
from multivoice_data import cli
from multivoice_data.cli import load_config, main
from multivoice_data.errors import ShardError
from multivoice_data.manifest import read_manifest, read_rejections
from multivoice_data.shard import read_index, read_shard, verify_index_complete, verify_shards

TEXT = "Салом, ин санҷиши сифати садо аст."

CONFIG = """\
[input]
recordings_dir = "recordings"
transcripts = "transcripts.tsv"
language = "tg"
source = "pilot-test"
license = "CC0"

[output]
work_dir = "work"
sample_rate = 24000
target_lufs = -16.0
shard_mb = 256.0
audio_format = "flac"
"""


def build_workspace(tmp_path, clean_utterance):
    recordings = tmp_path / "recordings"
    recordings.mkdir()
    for name, seed in (("rec-a.wav", 0), ("rec-b.wav", 10), ("rec-c.wav", 20)):
        sf.write(recordings / name, clean_utterance(seed), 16000, subtype="PCM_16")
    (tmp_path / "transcripts.tsv").write_text(
        f"rec-a.wav\tpilot-a\t{TEXT}\nrec-b.wav\tpilot-b\t{TEXT}\nrec-c.wav\tpilot-c\t\n",
        encoding="utf-8",
    )
    config = tmp_path / "pipeline.toml"
    config.write_text(CONFIG, encoding="utf-8")
    return config


def check_outputs(tmp_path):
    work = tmp_path / "work"
    accepted = read_manifest(work / "accepted.jsonl")
    assert [u.id for u in accepted] == ["rec-a-0000", "rec-b-0000"]
    for utterance in accepted:
        assert utterance.sample_rate == 24000
        assert utterance.split in {"train", "dev", "test"}
        assert utterance.normalized_text
        assert utterance.quality is not None
        assert utterance.quality.loudness_lufs is not None
        assert -35.0 <= utterance.quality.loudness_lufs <= -10.0
        prepared, prepared_sr = sf.read(work / utterance.audio_path, dtype="float64")
        assert prepared_sr == 24000
        assert approximate_loudness_lufs(prepared) == pytest.approx(-16.0, abs=0.5)
    rejected = read_rejections(work / "rejected.jsonl")
    assert len(rejected) == 1
    assert rejected[0].id == "rec-c-0000"
    assert rejected[0].reasons == ("speech_rate",)
    index = read_index(work / "shards" / "index.json")
    assert index.num_samples == 2
    verify_shards(work / "shards" / "index.json")
    samples = []
    for info in index.shards:
        samples.extend(read_shard(work / "shards" / info.name))
    assert [s.key for s in samples] == ["rec-a-0000", "rec-b-0000"]
    for sample in samples:
        assert sample.phonemes
        assert sample.metadata["language"] == "tg"
    datasheet = (work / "datasheet.md").read_text(encoding="utf-8")
    assert "pilot-test" in datasheet
    assert "| speech_rate | 1 |" in datasheet
    assert "To be completed by the dataset maintainer" in datasheet


class TestRun:
    def test_end_to_end(self, tmp_path, clean_utterance):
        config = build_workspace(tmp_path, clean_utterance)
        assert main(["run", "--config", str(config)]) == 0
        check_outputs(tmp_path)

    def test_idempotent_rerun(self, tmp_path, clean_utterance, capsys):
        config = build_workspace(tmp_path, clean_utterance)
        assert main(["run", "--config", str(config)]) == 0
        work = tmp_path / "work"
        accepted_before = (work / "accepted.jsonl").read_bytes()
        index_before = (work / "shards" / "index.json").read_bytes()
        capsys.readouterr()
        assert main(["run", "--config", str(config)]) == 0
        assert (work / "accepted.jsonl").read_bytes() == accepted_before
        assert (work / "shards" / "index.json").read_bytes() == index_before
        output = capsys.readouterr().out
        assert "(cached)" in output
        assert "up to date" in output

    def test_individual_steps(self, tmp_path, clean_utterance):
        config = build_workspace(tmp_path, clean_utterance)
        for step in ("segment", "filter", "shard", "datasheet"):
            assert main([step, "--config", str(config)]) == 0
        check_outputs(tmp_path)

    def test_segment_writes_manifest(self, tmp_path, clean_utterance):
        config = build_workspace(tmp_path, clean_utterance)
        assert main(["segment", "--config", str(config)]) == 0
        segments = read_manifest(tmp_path / "work" / "segments.jsonl")
        assert len(segments) == 3
        assert segments[2].text == ""
        assert segments[0].text == TEXT


class TestErrors:
    def test_missing_config(self, tmp_path):
        assert main(["run", "--config", str(tmp_path / "nope.toml")]) == 1

    def test_invalid_toml(self, tmp_path):
        config = tmp_path / "bad.toml"
        config.write_text("[input\n", encoding="utf-8")
        assert main(["run", "--config", str(config)]) == 1

    def test_unknown_section(self, tmp_path, clean_utterance):
        config = build_workspace(tmp_path, clean_utterance)
        config.write_text(CONFIG + "\n[bogus]\nx = 1\n", encoding="utf-8")
        assert main(["run", "--config", str(config)]) == 1

    def test_unknown_vad_key(self, tmp_path, clean_utterance):
        config = build_workspace(tmp_path, clean_utterance)
        config.write_text(CONFIG + "\n[vad]\nnope = 1.0\n", encoding="utf-8")
        assert main(["run", "--config", str(config)]) == 1

    def test_bad_transcripts(self, tmp_path, clean_utterance):
        config = build_workspace(tmp_path, clean_utterance)
        (tmp_path / "transcripts.tsv").write_text("rec-a.wav\tpilot-a\n", encoding="utf-8")
        assert main(["run", "--config", str(config)]) == 1

    @pytest.mark.parametrize(
        "section",
        [
            "\n[quality]\nnope = 1.0\n",
            '\n[quality]\nmin_snr_db = "loud"\n',
            "\n[quality]\nsample_rate = 24000.0\n",
            "\n[quality]\nmax_clipping_ratio = true\n",
        ],
    )
    def test_bad_quality_config(self, tmp_path, clean_utterance, section):
        config = build_workspace(tmp_path, clean_utterance)
        config.write_text(CONFIG + section, encoding="utf-8")
        assert main(["run", "--config", str(config)]) == 1

    def test_missing_recording(self, tmp_path, clean_utterance):
        config = build_workspace(tmp_path, clean_utterance)
        (tmp_path / "recordings" / "rec-a.wav").unlink()
        assert main(["run", "--config", str(config)]) == 1


class TestLoadConfig:
    def test_defaults(self, tmp_path):
        config = tmp_path / "minimal.toml"
        config.write_text(
            '[input]\nrecordings_dir = "rec"\ntranscripts = "t.tsv"\n'
            'language = "tg"\nsource = "s"\nlicense = "CC0"\n',
            encoding="utf-8",
        )
        loaded = load_config(config)
        assert loaded.sample_rate == 24000
        assert loaded.target_lufs == -16.0
        assert loaded.shard_mb == 256.0
        assert loaded.audio_format == "flac"
        assert loaded.work_dir == tmp_path / "work"
        assert loaded.recordings_dir == tmp_path / "rec"
        assert loaded.segment_max_s == 15.0
        assert loaded.split_train == 0.9

    def test_overrides(self, tmp_path):
        config = tmp_path / "full.toml"
        config.write_text(
            CONFIG
            + "\n[vad]\nonset_db = -35.0\n\n[quality]\nmin_snr_db = 20.0\nsample_rate = 24000\n"
            + "\n[segment]\nmax_duration_s = 10.0\n\n[split]\ntrain = 0.8\ndev = 0.1\n",
            encoding="utf-8",
        )
        loaded = load_config(config)
        assert loaded.vad.onset_db == -35.0
        assert loaded.quality.min_snr_db == 20.0
        assert loaded.quality.sample_rate == 24000
        assert loaded.segment_max_s == 10.0
        assert loaded.split_train == 0.8
        assert loaded.split_dev == 0.1

    def test_invalid_audio_format(self, tmp_path):
        config = tmp_path / "bad.toml"
        config.write_text(
            '[input]\nrecordings_dir = "rec"\ntranscripts = "t.tsv"\n'
            'language = "tg"\nsource = "s"\nlicense = "CC0"\n'
            '[output]\naudio_format = "mp3"\n',
            encoding="utf-8",
        )
        assert main(["run", "--config", str(config)]) == 1


def _build(base, clean_utterance, config_text=CONFIG, n=3):
    recordings = base / "recordings"
    recordings.mkdir()
    lines = []
    for i in range(n):
        name = f"rec-{i}.wav"
        sf.write(recordings / name, clean_utterance(i * 10), 16000, subtype="PCM_16")
        lines.append(f"{name}\tspk-{i}\t{TEXT}")
    (base / "transcripts.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    config = base / "pipeline.toml"
    config.write_text(config_text, encoding="utf-8")
    return config


def _snapshot(base):
    work = base / "work"
    snap = {"accepted.jsonl": (work / "accepted.jsonl").read_bytes()}
    shards = work / "shards"
    snap["index.json"] = (shards / "index.json").read_bytes()
    for info in read_index(shards / "index.json").shards:
        snap[info.name] = (shards / info.name).read_bytes()
    return snap


class TestCacheCorrectness:
    def test_changed_config_matches_clean_build(self, tmp_path, clean_utterance):
        changed = CONFIG.replace("target_lufs = -16.0", "target_lufs = -20.0")
        a = tmp_path / "a"
        a.mkdir()
        cfg_a = _build(a, clean_utterance)
        assert main(["run", "--config", str(cfg_a)]) == 0
        cfg_a.write_text(changed, encoding="utf-8")
        assert main(["run", "--config", str(cfg_a)]) == 0
        b = tmp_path / "b"
        b.mkdir()
        cfg_b = _build(b, clean_utterance, changed)
        assert main(["run", "--config", str(cfg_b)]) == 0
        assert _snapshot(a) == _snapshot(b)

    def test_changed_license_matches_clean_build(self, tmp_path, clean_utterance):
        changed = CONFIG.replace('license = "CC0"', 'license = "CC-BY-4.0"')
        a = tmp_path / "a"
        a.mkdir()
        cfg_a = _build(a, clean_utterance)
        assert main(["run", "--config", str(cfg_a)]) == 0
        cfg_a.write_text(changed, encoding="utf-8")
        assert main(["run", "--config", str(cfg_a)]) == 0
        b = tmp_path / "b"
        b.mkdir()
        cfg_b = _build(b, clean_utterance, changed)
        assert main(["run", "--config", str(cfg_b)]) == 0
        assert _snapshot(a) == _snapshot(b)
        accepted = read_manifest(a / "work" / "accepted.jsonl")
        assert accepted
        assert all(u.license == "CC-BY-4.0" for u in accepted)

    def test_reverted_config_matches_clean_build(self, tmp_path, clean_utterance):
        a = tmp_path / "a"
        a.mkdir()
        cfg_a = _build(a, clean_utterance)
        assert main(["run", "--config", str(cfg_a)]) == 0
        original = _snapshot(a)
        cfg_a.write_text(
            CONFIG.replace("target_lufs = -16.0", "target_lufs = -20.0"), encoding="utf-8"
        )
        assert main(["run", "--config", str(cfg_a)]) == 0
        cfg_a.write_text(CONFIG, encoding="utf-8")
        assert main(["run", "--config", str(cfg_a)]) == 0
        assert _snapshot(a) == original

    def test_smaller_dataset_matches_clean_build(self, tmp_path, clean_utterance):
        small_mb = CONFIG.replace("shard_mb = 256.0", "shard_mb = 0.005")
        a = tmp_path / "a"
        a.mkdir()
        cfg_a = _build(a, clean_utterance, small_mb, n=3)
        assert main(["run", "--config", str(cfg_a)]) == 0
        assert len(read_index(a / "work" / "shards" / "index.json").shards) == 3
        (a / "recordings" / "rec-2.wav").unlink()
        lines = (a / "transcripts.tsv").read_text(encoding="utf-8").splitlines()
        (a / "transcripts.tsv").write_text("\n".join(lines[:2]) + "\n", encoding="utf-8")
        assert main(["run", "--config", str(cfg_a)]) == 0
        b = tmp_path / "b"
        b.mkdir()
        cfg_b = _build(b, clean_utterance, small_mb, n=2)
        assert main(["run", "--config", str(cfg_b)]) == 0
        assert _snapshot(a) == _snapshot(b)
        shards = a / "work" / "shards"
        managed = {i.name for i in read_index(shards / "index.json").shards}
        present = {p.name for p in shards.glob("*.tar")}
        assert present == managed

    def test_overwritten_output_is_rebuilt(self, tmp_path, clean_utterance):
        a = tmp_path / "a"
        a.mkdir()
        cfg_a = _build(a, clean_utterance, n=1)
        assert main(["run", "--config", str(cfg_a)]) == 0
        original = _snapshot(a)
        normalized = a / "work" / "normalized" / "rec-0-0000.wav"
        data, sr = sf.read(normalized, dtype="float64")
        sf.write(normalized, data * 0.5, sr, subtype="PCM_16")
        assert main(["run", "--config", str(cfg_a)]) == 0
        assert _snapshot(a) == original


class TestRegressions:
    def test_clean_burst_with_noise_context_passes(self, tmp_path, burst, pause):
        recordings = tmp_path / "recordings"
        recordings.mkdir()
        audio = np.concatenate([pause(0.3, 1), burst(1.7, 2), pause(0.3, 3)])
        sf.write(recordings / "rec.wav", audio, 16000, subtype="PCM_16")
        (tmp_path / "transcripts.tsv").write_text(f"rec.wav\tspk\t{TEXT}\n", encoding="utf-8")
        config = tmp_path / "pipeline.toml"
        config.write_text(CONFIG, encoding="utf-8")
        assert main(["run", "--config", str(config)]) == 0
        accepted = read_manifest(tmp_path / "work" / "accepted.jsonl")
        assert len(accepted) == 1
        assert read_rejections(tmp_path / "work" / "rejected.jsonl") == []

    def test_partial_transcript_requires_retranscription(self, tmp_path, burst, pause):
        recordings = tmp_path / "recordings"
        recordings.mkdir()
        audio = np.concatenate(
            [pause(0.3, 1), burst(0.5, 2), pause(2.5, 3), burst(1.7, 4), pause(0.3, 5)]
        )
        sf.write(recordings / "rec.wav", audio, 16000, subtype="PCM_16")
        (tmp_path / "transcripts.tsv").write_text(f"rec.wav\tspk\t{TEXT}\n", encoding="utf-8")
        config = tmp_path / "pipeline.toml"
        config.write_text(CONFIG + "\n[segment]\nmax_duration_s = 2.0\n", encoding="utf-8")
        assert main(["segment", "--config", str(config)]) == 0
        segments = read_manifest(tmp_path / "work" / "segments.jsonl")
        assert len(segments) == 1
        assert segments[0].text == ""
        assert main(["run", "--config", str(config)]) == 0
        rejected = read_rejections(tmp_path / "work" / "rejected.jsonl")
        assert len(rejected) == 1
        assert "speech_rate" in rejected[0].reasons

    def test_shard_streams_samples(self, tmp_path, clean_utterance, monkeypatch):
        config = _build(tmp_path, clean_utterance, n=5)
        assert main(["segment", "--config", str(config)]) == 0
        assert main(["filter", "--config", str(config)]) == 0
        live = 0
        peak = 0
        orig = cli._load_audio

        def release():
            nonlocal live
            live -= 1

        def tracking(path):
            nonlocal live, peak
            audio, sample_rate = orig(path)
            live += 1
            peak = max(peak, live)
            weakref.finalize(audio, release)
            return audio, sample_rate

        monkeypatch.setattr(cli, "_load_audio", tracking)
        assert main(["shard", "--config", str(config)]) == 0
        assert peak <= 2
        assert read_index(tmp_path / "work" / "shards" / "index.json").num_samples == 5


class TestSecondReviewRegressions:
    def test_long_burst_with_one_second_noise_keeps_snr(self, tmp_path, burst, pause):
        recordings = tmp_path / "recordings"
        recordings.mkdir()
        audio = np.concatenate([pause(1.0, 1), burst(8.0, 2), pause(1.0, 3)])
        sf.write(recordings / "rec.wav", audio, 16000, subtype="PCM_16")
        text = " ".join([TEXT] * 4)
        (tmp_path / "transcripts.tsv").write_text(f"rec.wav\tspk\t{text}\n", encoding="utf-8")
        config = tmp_path / "pipeline.toml"
        config.write_text(CONFIG, encoding="utf-8")
        assert main(["run", "--config", str(config)]) == 0
        accepted = read_manifest(tmp_path / "work" / "accepted.jsonl")
        assert len(accepted) == 1
        assert accepted[0].quality is not None
        assert accepted[0].quality.snr_db > 30.0
        assert read_rejections(tmp_path / "work" / "rejected.jsonl") == []

    def test_dropped_short_burst_blocks_transcript_inheritance(self, tmp_path, burst, pause):
        recordings = tmp_path / "recordings"
        recordings.mkdir()
        audio = np.concatenate(
            [pause(0.3, 1), burst(0.15, 2), pause(1.0, 3), burst(1.7, 4), pause(0.3, 5)]
        )
        sf.write(recordings / "rec.wav", audio, 16000, subtype="PCM_16")
        (tmp_path / "transcripts.tsv").write_text(f"rec.wav\tspk\t{TEXT}\n", encoding="utf-8")
        config = tmp_path / "pipeline.toml"
        config.write_text(CONFIG + "\n[segment]\nmax_duration_s = 2.0\n", encoding="utf-8")
        assert main(["segment", "--config", str(config)]) == 0
        segments = read_manifest(tmp_path / "work" / "segments.jsonl")
        assert len(segments) == 1
        assert segments[0].text == ""

    def test_edited_manifest_license_not_served_from_cache(self, tmp_path, clean_utterance):
        config = _build(tmp_path, clean_utterance, n=1)
        assert main(["run", "--config", str(config)]) == 0
        seg_path = tmp_path / "work" / "segments.jsonl"
        seg_path.write_text(
            seg_path.read_text(encoding="utf-8").replace("CC0", "CC-BY-4.0"), encoding="utf-8"
        )
        assert main(["filter", "--config", str(config)]) == 0
        accepted = read_manifest(tmp_path / "work" / "accepted.jsonl")
        assert accepted
        assert all(u.license == "CC-BY-4.0" for u in accepted)

    def test_cache_hit_repairs_interrupted_cleanup(self, tmp_path, clean_utterance):
        config = _build(tmp_path, clean_utterance, n=1)
        assert main(["run", "--config", str(config)]) == 0
        stale = tmp_path / "work" / "shards" / "shard-00007.tar"
        stale.write_bytes(b"withdrawn")
        assert main(["shard", "--config", str(config)]) == 0
        assert not stale.exists()

    def test_legacy_index_upgrade_cleans_obsolete(self, tmp_path, clean_utterance):
        config = _build(tmp_path, clean_utterance, n=1)
        assert main(["run", "--config", str(config)]) == 0
        shards = tmp_path / "work" / "shards"
        legacy = json.loads((shards / "index.json").read_text(encoding="utf-8"))
        del legacy["fingerprint"]
        (shards / "index.json").write_text(json.dumps(legacy), encoding="utf-8")
        stale = shards / "shard-00003.tar"
        stale.write_bytes(b"old")
        assert main(["shard", "--config", str(config)]) == 0
        assert not stale.exists()
        verify_shards(shards / "index.json")


def _write_recording(base, audio, text, config_extra=""):
    recordings = base / "recordings"
    recordings.mkdir()
    sf.write(recordings / "rec.wav", audio, 16000, subtype="PCM_16")
    (base / "transcripts.tsv").write_text(f"rec.wav\tspk\t{text}\n", encoding="utf-8")
    config = base / "pipeline.toml"
    config.write_text(CONFIG + config_extra, encoding="utf-8")
    return config


def _downgrade_cache(work):
    """Rewrite cache.json the way the previous round wrote segment entries."""
    cache_path = work / "cache.json"
    cache = json.loads(cache_path.read_text(encoding="utf-8"))
    legacy = {}
    for key, entry in cache.items():
        if key.startswith("segment"):
            for row in entry["rows"]:
                row.pop("noise_floor_db", None)
            entry.pop("schema", None)
            key = "segment:" + key.split(":", 1)[1]
        legacy[key] = entry
    cache_path.write_text(json.dumps(legacy), encoding="utf-8")


class TestThirdReviewSegmentCache:
    def _upgrade_matches_fresh(self, tmp_path, audio, text, extra):
        """Build fresh, build under a previous-format cache, return the upgraded work dir."""
        fresh_dir = tmp_path / "fresh"
        fresh_dir.mkdir()
        upgraded_dir = tmp_path / "upgraded"
        upgraded_dir.mkdir()
        fresh = _write_recording(fresh_dir, audio, text, extra)
        upgraded = _write_recording(upgraded_dir, audio, text, extra)
        assert main(["run", "--config", str(fresh)]) == 0
        assert main(["run", "--config", str(upgraded)]) == 0
        work = upgraded_dir / "work"
        _downgrade_cache(work)
        (work / "segments.jsonl").unlink()
        assert main(["run", "--config", str(upgraded)]) == 0
        for name in ("segments.jsonl", "accepted.jsonl", "rejected.jsonl"):
            assert (work / name).read_bytes() == (fresh_dir / "work" / name).read_bytes()
        return work

    def test_legacy_cache_keeps_long_utterance_snr(self, tmp_path, burst, pause):
        audio = np.concatenate([pause(1.0, 1), burst(8.0, 2), pause(1.0, 3)])
        work = self._upgrade_matches_fresh(tmp_path, audio, " ".join([TEXT] * 4), "")
        accepted = read_manifest(work / "accepted.jsonl")
        assert len(accepted) == 1
        assert accepted[0].quality is not None
        assert accepted[0].quality.snr_db > 30.0
        assert read_rejections(work / "rejected.jsonl") == []

    def test_legacy_cache_keeps_partial_transcript_blocked(self, tmp_path, burst, pause):
        audio = np.concatenate(
            [pause(0.3, 1), burst(0.15, 2), pause(1.0, 3), burst(1.7, 4), pause(0.3, 5)]
        )
        extra = "\n[segment]\nmax_duration_s = 2.0\n"
        work = self._upgrade_matches_fresh(tmp_path, audio, TEXT, extra)
        assert read_manifest(work / "segments.jsonl")[0].text == ""
        assert len(read_rejections(work / "rejected.jsonl")) == 1

    def test_entry_without_noise_floor_or_schema_is_a_miss(self, tmp_path, burst, pause):
        audio = np.concatenate([pause(0.3, 1), burst(1.7, 2), pause(0.3, 3)])
        config = _write_recording(tmp_path, audio, TEXT)
        assert main(["segment", "--config", str(config)]) == 0
        work = tmp_path / "work"
        cache = json.loads((work / "cache.json").read_text(encoding="utf-8"))
        (entry,) = cache.values()
        assert entry["schema"] == cli._SEGMENT_CACHE_SCHEMA
        assert cli._segment_cache_valid(work, entry)
        for mutate in (
            lambda e: e.pop("schema"),
            lambda e: e.update(schema=cli._SEGMENT_CACHE_SCHEMA - 1),
            lambda e: [r.pop("noise_floor_db") for r in e["rows"]],
            lambda e: [r.update(noise_floor_db=None) for r in e["rows"]],
        ):
            broken = json.loads(json.dumps(entry))
            mutate(broken)
            assert not cli._segment_cache_valid(work, broken)


class TestThirdReviewShards:
    SMALL_SHARDS = CONFIG.replace("shard_mb = 256.0", "shard_mb = 0.001")

    def test_incomplete_index_triggers_rebuild_not_deletion(self, tmp_path, clean_utterance):
        config = _build(tmp_path, clean_utterance, self.SMALL_SHARDS, n=3)
        assert main(["run", "--config", str(config)]) == 0
        shards = tmp_path / "work" / "shards"
        original = _snapshot(tmp_path)
        assert len([n for n in original if n.endswith(".tar")]) >= 2
        data = json.loads((shards / "index.json").read_text(encoding="utf-8"))
        dropped = data["shards"].pop()
        data["num_samples"] -= dropped["num_samples"]
        data["total_bytes"] -= dropped["size_bytes"]
        (shards / "index.json").write_text(json.dumps(data), encoding="utf-8")
        with pytest.raises(ShardError):
            verify_index_complete(shards / "index.json", {"rec-0-0000", "rec-1-0000", "rec-2-0000"})
        assert main(["shard", "--config", str(config)]) == 0
        # The valid archives survive and the index is whole again.
        assert _snapshot(tmp_path) == original
