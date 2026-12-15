from multivoice_data.datasheet import generate_datasheet
from multivoice_data.manifest import Rejection, Utterance


def _utterance(ident, speaker, source, license_name, duration, split):
    return Utterance(
        id=ident,
        audio_path=f"audio/{ident}.wav",
        text="салом дунё",
        normalized_text="салом дунё",
        speaker_id=speaker,
        language="tg",
        duration_s=duration,
        sample_rate=24000,
        source=source,
        license=license_name,
        split=split,
    )


def _manifest():
    return [
        _utterance("u1", "spk-a", "pilot", "CC0", 1800.0, "train"),
        _utterance("u2", "spk-a", "pilot", "CC0", 3600.0, "train"),
        _utterance("u3", "spk-b", "corpus", "Apache-2.0", 1800.0, "dev"),
        _utterance("u4", "spk-b", "corpus", "Apache-2.0", 3600.0, "test"),
    ]


class TestComputedStats:
    def test_title_and_totals(self):
        text = generate_datasheet(_manifest(), dataset_name="pilot")
        assert 'title: "Datasheet: pilot"' in text
        assert "# Datasheet: pilot" in text
        assert "- Utterances: 4" in text
        assert "- Total duration: 3.00 h (measured)" in text
        assert "- Speakers: 2" in text

    def test_hours_per_speaker(self):
        text = generate_datasheet(_manifest())
        assert "| spk-a | 2 | 1.50 |" in text
        assert "| spk-b | 2 | 1.50 |" in text

    def test_hours_per_split(self):
        text = generate_datasheet(_manifest())
        assert "| train | 2 | 1.50 |" in text
        assert "| dev | 1 | 0.50 |" in text
        assert "| test | 1 | 1.00 |" in text

    def test_hours_per_source(self):
        text = generate_datasheet(_manifest())
        assert "| pilot | 2 | 1.50 |" in text
        assert "| corpus | 2 | 1.50 |" in text

    def test_license_table(self):
        text = generate_datasheet(_manifest())
        assert "| CC0 | 2 | 1.50 |" in text
        assert "| Apache-2.0 | 2 | 1.50 |" in text

    def test_duration_histogram(self):
        text = generate_datasheet(_manifest())
        assert "| >=30 s | 4 |" in text
        assert "| <1 s | 0 |" in text

    def test_rejection_counts(self):
        rejections = [
            Rejection("x1", "audio/x1.wav", ("snr", "duration")),
            Rejection("x2", "audio/x2.wav", ("snr",)),
        ]
        text = generate_datasheet(_manifest(), rejections)
        assert "| snr | 2 |" in text
        assert "| duration | 1 |" in text

    def test_text_stats(self):
        text = generate_datasheet(_manifest())
        assert "- Non-whitespace characters (normalized text): 36" in text
        assert "- Mean characters per utterance: 9.0" in text
        assert "- Unique word forms: 2" in text

    def test_unassigned_split_label(self):
        record = _utterance("u1", "spk-a", "pilot", "CC0", 2.0, None)
        text = generate_datasheet([record])
        assert "| unassigned | 1 |" in text


class TestDisjointness:
    def test_disjoint_claim_when_disjoint(self):
        records = [
            _utterance("u1", "spk-a", "pilot", "CC0", 2.0, "train"),
            _utterance("u2", "spk-b", "pilot", "CC0", 2.0, "dev"),
            _utterance("u3", "spk-c", "pilot", "CC0", 2.0, "test"),
        ]
        text = generate_datasheet(records)
        assert "speaker-disjoint: no speaker appears in more than one split" in text
        assert "overlap" not in text

    def test_overlap_reported_not_claimed(self):
        records = [
            _utterance("u1", "spk-a", "pilot", "CC0", 2.0, "train"),
            _utterance("u2", "spk-a", "pilot", "CC0", 2.0, "dev"),
        ]
        text = generate_datasheet(records)
        assert "speaker overlap across splits" in text
        assert "speaker-disjoint: no speaker appears" not in text
        assert "| spk-a | dev, train |" in text


class TestMaintainerFields:
    def test_human_fields_marked_not_invented(self):
        text = generate_datasheet(_manifest())
        assert text.count("To be completed by the dataset maintainer") >= 6
        for section in (
            "## Motivation",
            "## Collection process",
            "## Uses",
            "## Distribution",
            "## Maintenance",
        ):
            assert section in text

    def test_empty_manifest(self):
        text = generate_datasheet([])
        assert "- Utterances: 0" in text
        assert "- Total duration: 0.00 h (measured)" in text
        assert "No rejections recorded." in text
        assert "- Mean characters per utterance: 0.0" in text
