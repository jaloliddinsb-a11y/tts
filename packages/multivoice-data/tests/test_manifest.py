import json

import pytest

from multivoice_data.errors import ManifestError
from multivoice_data.manifest import (
    QualityMetrics,
    Rejection,
    Utterance,
    assign_split,
    read_manifest,
    read_rejections,
    split_by_speaker,
    write_manifest,
    write_rejections,
)


def _utterance(ident="u1", speaker="spk-a", duration=2.0, quality=None, split=None):
    return Utterance(
        id=ident,
        audio_path=f"audio/{ident}.wav",
        text="салом",
        normalized_text="салом",
        speaker_id=speaker,
        language="tg",
        duration_s=duration,
        sample_rate=16000,
        source="test",
        license="CC0",
        quality=quality,
        split=split,
    )


class TestRoundTrip:
    def test_write_read_equal(self, tmp_path):
        metrics = QualityMetrics(
            clipping_ratio=0.0,
            snr_db=40.0,
            loudness_lufs=-16.0,
            silence_ratio=0.1,
            speech_rate=12.0,
        )
        utterances = [
            _utterance("u1", quality=metrics, split="train"),
            _utterance("u2", speaker="spk-b"),
        ]
        path = tmp_path / "manifest.jsonl"
        write_manifest(utterances, path)
        assert read_manifest(path) == utterances

    def test_silence_loudness_null_round_trips(self, tmp_path):
        metrics = QualityMetrics(0.0, 0.0, None, 1.0, 0.0)
        path = tmp_path / "manifest.jsonl"
        write_manifest([_utterance(quality=metrics)], path)
        loaded = read_manifest(path)
        assert loaded[0].quality is not None
        assert loaded[0].quality.loudness_lufs is None

    def test_unicode_preserved(self, tmp_path):
        path = tmp_path / "manifest.jsonl"
        write_manifest([_utterance()], path)
        assert "салом" in path.read_text(encoding="utf-8")

    def test_rejections_round_trip(self, tmp_path):
        rejections = [Rejection("u1", "audio/u1.wav", ("snr", "duration"))]
        path = tmp_path / "rejected.jsonl"
        write_rejections(rejections, path)
        assert read_rejections(path) == rejections


class TestValidation:
    def test_empty_required_field(self):
        with pytest.raises(ManifestError):
            _utterance(ident="")

    def test_negative_duration(self):
        with pytest.raises(ManifestError):
            _utterance(duration=-1.0)

    def test_invalid_split(self):
        with pytest.raises(ManifestError):
            _utterance(split="validation")

    def test_invalid_sample_rate(self):
        with pytest.raises(ManifestError):
            Utterance(
                id="u1",
                audio_path="a.wav",
                text="",
                normalized_text="",
                speaker_id="s",
                language="tg",
                duration_s=1.0,
                sample_rate=0,
                source="test",
                license="CC0",
            )

    def test_missing_key(self, tmp_path):
        path = tmp_path / "bad.jsonl"
        row = _utterance().to_dict()
        del row["speaker_id"]
        path.write_text(json.dumps(row) + "\n", encoding="utf-8")
        with pytest.raises(ManifestError):
            read_manifest(path)

    def test_unknown_key(self, tmp_path):
        path = tmp_path / "bad.jsonl"
        row = _utterance().to_dict()
        row["extra"] = 1
        path.write_text(json.dumps(row) + "\n", encoding="utf-8")
        with pytest.raises(ManifestError):
            read_manifest(path)

    def test_wrong_type(self, tmp_path):
        path = tmp_path / "bad.jsonl"
        row = _utterance().to_dict()
        row["duration_s"] = "two"
        path.write_text(json.dumps(row) + "\n", encoding="utf-8")
        with pytest.raises(ManifestError):
            read_manifest(path)

    def test_invalid_json_line(self, tmp_path):
        path = tmp_path / "bad.jsonl"
        path.write_text("{not json}\n", encoding="utf-8")
        with pytest.raises(ManifestError, match=":1:"):
            read_manifest(path)

    def test_duplicate_ids_on_write(self, tmp_path):
        with pytest.raises(ManifestError):
            write_manifest([_utterance(), _utterance()], tmp_path / "m.jsonl")

    def test_duplicate_ids_on_read(self, tmp_path):
        path = tmp_path / "m.jsonl"
        row = json.dumps(_utterance().to_dict(), sort_keys=True)
        path.write_text(row + "\n" + row + "\n", encoding="utf-8")
        with pytest.raises(ManifestError):
            read_manifest(path)

    def test_bad_quality_object(self, tmp_path):
        path = tmp_path / "bad.jsonl"
        row = _utterance().to_dict()
        row["quality"] = {"clipping_ratio": 0.0}
        path.write_text(json.dumps(row) + "\n", encoding="utf-8")
        with pytest.raises(ManifestError):
            read_manifest(path)

    def test_bad_rejection_schema(self, tmp_path):
        path = tmp_path / "bad.jsonl"
        path.write_text('{"id": "u1"}\n', encoding="utf-8")
        with pytest.raises(ManifestError):
            read_rejections(path)


class TestSplit:
    def test_known_hashes(self):
        assert assign_split("spk-000") == "train"
        assert assign_split("spk-063") == "dev"
        assert assign_split("spk-005") == "test"

    def test_deterministic(self):
        for i in range(50):
            speaker = f"speaker-{i}"
            assert assign_split(speaker) == assign_split(speaker)

    def test_distribution_and_disjointness(self):
        utterances = [_utterance(f"u{i}", speaker=f"spk-{i:03d}") for i in range(300)]
        split = split_by_speaker(utterances)
        counts = {"train": 0, "dev": 0, "test": 0}
        by_split = {"train": set(), "dev": set(), "test": set()}
        for record in split:
            assert record.split is not None
            counts[record.split] += 1
            by_split[record.split].add(record.speaker_id)
        assert counts == {"train": 278, "dev": 10, "test": 12}
        assert not by_split["train"] & by_split["dev"]
        assert not by_split["train"] & by_split["test"]
        assert not by_split["dev"] & by_split["test"]

    def test_same_speaker_same_split(self):
        utterances = [_utterance(f"u{i}", speaker="one-speaker") for i in range(20)]
        splits = {record.split for record in split_by_speaker(utterances)}
        assert len(splits) == 1

    def test_rerun_is_identical(self):
        utterances = [_utterance(f"u{i}", speaker=f"spk-{i % 7}") for i in range(30)]
        assert split_by_speaker(utterances) == split_by_speaker(utterances)

    @pytest.mark.parametrize(
        ("train", "dev"),
        [(0.0, 0.1), (0.9, -0.1), (0.95, 0.1)],
    )
    def test_invalid_fractions(self, train, dev):
        with pytest.raises(ManifestError):
            assign_split("spk", train, dev)
