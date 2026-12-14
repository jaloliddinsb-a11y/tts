# /// script
# requires-python = ">=3.12"
# dependencies = ["pyarrow==26.0.1", "numpy>=2,<3", "soundfile==0.14.0"]
# ///
"""Audit FLEURS Tajik for evaluation only. Never feed these rows to training."""

import argparse
import hashlib
import io
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

ROOT = Path(__file__).resolve().parent
BASE = "https://huggingface.co/datasets/google/fleurs/resolve/refs%2Fconvert%2Fparquet/tg_tj"


def _clean(text):
    return " ".join(unicodedata.normalize("NFC", text).replace("\u200b", "").split())


def _key(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def _source(cache, split, digest):
    path = cache / f"{split}.parquet"
    if not path.exists():
        temp = path.with_suffix(".part")
        urlretrieve(f"{BASE}/{split}/0000.parquet", temp)
        temp.replace(path)
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"Checksum mismatch: {path}. Check upstream revision.")
    return pq.ParquetFile(path)


def _main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    hashes = json.loads((ROOT / "sha256.json").read_text())
    seen, owners, report = set(), {}, {}
    all_text = set()
    for split in ("test", "validation", "train"):
        source = _source(args.cache, split, hashes[split])
        reasons = Counter()
        total = kept = count = 0
        lines = []
        for batch in source.iter_batches(batch_size=16):
            for row in batch.to_pylist():
                audio = row["audio"]["bytes"]
                samples, rate = sf.read(io.BytesIO(audio), dtype="float32")
                if rate != 16000 or samples.ndim != 1 or row["language"] != "Tajik":
                    raise ValueError("Unexpected source format")
                n = len(samples)
                total += n
                text = _clean(row["raw_transcription"])
                key = _key(text)
                all_text.add(key)
                digest = hashlib.sha256(samples.astype("<f4").tobytes()).hexdigest()
                flags = []
                gain = 1.0
                if not key or not re.search("[а-я]", key):  # noqa: RUF001
                    flags.append("missing_cyrillic")
                if n != row["num_samples"]:
                    flags.append("length_mismatch")
                if not rate <= n <= 30 * rate:
                    flags.append("duration")
                if not np.isfinite(samples).all() or not n:
                    flags.append("invalid")
                else:
                    peak = float(np.max(np.abs(samples)))
                    gain = min(1000.0, 10 ** (-3 / 20) / max(peak, 1e-10))
                    if np.std(samples.astype(float)) * gain < 10 ** (-50 / 20):
                        flags.append("quiet")
                    if np.mean(np.abs(samples) >= 0.999) > 0.001:
                        flags.append("clipping")
                if digest in seen:
                    flags.append("duplicate_audio")
                if owners.get(key, split) != split:
                    flags.append("cross_split_text")
                uid = f"{split}-{len(lines):05}"
                scaled = samples * np.float32(gain)
                if not flags:
                    seen.add(digest)
                    owners[key] = split
                    count += 1
                    kept += n
                    if args.export:
                        dest = args.cache / "eval_only" / split
                        dest.mkdir(parents=True, exist_ok=True)
                        sf.write(dest / f"{uid}.wav", scaled, rate, subtype="FLOAT")
                reasons.update(flags)
                item = dict(
                    uid=uid,
                    source_id=row["id"],
                    text=text,
                    samples=n,
                    source_sha256=digest,
                    gain=gain,
                    pcm_sha256=hashlib.sha256(scaled.astype("<f4").tobytes()).hexdigest(),
                    review=flags,
                )
                lines.append(json.dumps(item, ensure_ascii=False))
        (ROOT / f"eval_only_{split}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
        report[split] = dict(
            rows=len(lines),
            accepted=count,
            seconds=total / rate,
            accepted_seconds=kept / rate,
            flags=dict(reasons),
        )
    prompts = (ROOT / "prompts.txt").read_text(encoding="utf-8").splitlines()
    keys = {_key(p) for p in prompts}
    if len(keys) != len(prompts) or keys.intersection(all_text) or "" in keys:
        raise ValueError("Duplicate, empty or overlapping prompt")
    report["prompts"] = len(keys)
    (ROOT / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    _main()
