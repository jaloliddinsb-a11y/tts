# /// script
# requires-python = ">=3.12"
# dependencies = ["pyarrow==26.0.1"]
# ///
"""Measure transcript leakage against FLEURS without retaining third-party text."""

import io
import json
import re
import subprocess
import unicodedata
from concurrent.futures import ThreadPoolExecutor

import pyarrow.parquet as pq
from collect import ROOT, _write


def _key(text):
    return " ".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFC", text).casefold()))


class _Remote(io.RawIOBase):
    def __init__(self, url, size):
        self.url = url
        self.size = size
        self.pos = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = (0, self.pos, self.size)[whence] + offset
        return self.pos

    def read(self, n=-1):
        n = min(n, self.size - self.pos) if n >= 0 else self.size - self.pos
        if n <= 0:
            return b""
        data = subprocess.check_output(
            [
                "curl",
                "-fsSL",
                "--retry",
                "2",
                "--max-time",
                "45",
                "--max-filesize",
                str(n),
                "-r",
                f"{self.pos}-{self.pos + n - 1}",
                self.url,
            ]
        )
        if len(data) != n:
            raise OSError("Truncated range")
        self.pos += n
        return data


def _batch(job):
    dataset, split, idx, field = job
    rev, sizes = PARTS[dataset][split]
    url = f"https://huggingface.co/datasets/{dataset}/resolve/{rev}/data/{split}-{idx:05}-of-{len(sizes):05}.parquet"
    with _Remote(url, sizes[idx]) as f:
        table = pq.ParquetFile(f).read(columns=[field], use_threads=False)
        return [_key(x) for x in table[field].to_pylist()]


PARTS = {
    "shunyalabs/tajik-speech-dataset": {
        k: ("da0da5d43793163df4752fd54ad097fd417f11c6", v)
        for k, v in dict(
            train=[490440289, 477283513, 477133517, 484545268],
            validation=[214911626],
            test=[271608110, 277090821],
        ).items()
    },
    "muhtasham/tajik-asr-augmented-test": {
        k: ("330c18adf596fa48e1b1f6d40ebb704bb041fd3c", v)
        for k, v in dict(train=[234649087], test=[37742988]).items()
    },
}


def _main():
    fleurs = {
        p.stem.split("_")[-1]: {
            _key(json.loads(line)["text"]) for line in p.read_text().splitlines()
        }
        for p in ROOT.parent.glob("eval_only_*.jsonl")
    }
    assert len(fleurs) == 3
    known = set.union(*fleurs.values())
    result = []
    with ThreadPoolExecutor(4) as pool:
        for dataset, field, sizes in [
            (
                "shunyalabs/tajik-speech-dataset",
                "transcript",
                dict(train=2298, validation=240, test=600),
            ),
            ("muhtasham/tajik-asr-augmented-test", "sentence", dict(train=1200, test=100)),
        ]:
            for split, n in sizes.items():
                jobs = [(dataset, split, i, field) for i in range(len(PARTS[dataset][split][1]))]
                texts = [x for batch in pool.map(_batch, jobs) for x in batch if x]
                assert len(texts) == n
                unique = set(texts)
                result.append(
                    [
                        dataset,
                        split,
                        n,
                        len(texts),
                        len(unique),
                        sum(t in known for t in texts),
                        len(unique & known),
                        len(unique & fleurs["test"]),
                    ]
                )
    _write(
        "overlap.csv",
        "dataset split expected read unique matching_rows matching_unique test_unique",
        result,
    )


if __name__ == "__main__":
    _main()
