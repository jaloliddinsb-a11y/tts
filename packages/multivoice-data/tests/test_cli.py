import pytest
import soundfile as sf

from multivoice_audio import approximate_loudness_lufs
from multivoice_data.cli import load_config, main
from multivoice_data.manifest import read_manifest, read_rejections
from multivoice_data.shard import read_index, read_shard, verify_shards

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
