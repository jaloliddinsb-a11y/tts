# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2,<3", "soundfile==0.14.0"]
# ///
"""Measure public MP3s in memory without saving or publishing audio."""

import csv
import hashlib
import io
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent


def _measure(url):
    response = subprocess.run(
        ["curl", "-fsS", "--max-filesize", "40000000", "--max-time", "40", url],
        capture_output=True,
        check=False,
    )
    if response.returncode:
        return [url, "fetch_error", "", "", "", "", "", ""]
    try:
        with sf.SoundFile(io.BytesIO(response.stdout)) as f:
            if f.format != "MP3" or f.frames > 100_000_000:
                raise ValueError
            samples = f.read(dtype="float32", always_2d=True)
            rms = np.sqrt(np.mean(np.square(samples, dtype=float)))
            peak = np.max(np.abs(samples))
            return [
                url,
                "decoded",
                hashlib.sha256(response.stdout).hexdigest(),
                round(len(samples) / f.samplerate, 3),
                f.samplerate,
                f.channels,
                round(float(peak), 5),
                round(float(rms), 5),
            ]
    except (ValueError, RuntimeError):
        return [url, "decode_error", "", "", "", "", "", ""]


def _main():
    with (ROOT / "pages.csv").open(encoding="utf-8-sig") as f:
        urls = sorted(
            {
                r["candidate"]
                for r in csv.DictReader(f)
                if r["candidate"].startswith("https://rfe-audio.rferl.org/")
                and r["candidate"].endswith(".mp3")
            }
        )
    with (
        ThreadPoolExecutor(2) as pool,
        (ROOT / "audio.csv").open("w", encoding="utf-8-sig", newline="") as f,
    ):
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["candidate", "status", "sha256", "seconds", "hz", "channels", "peak", "rms"])
        w.writerows(pool.map(_measure, urls))


if __name__ == "__main__":
    _main()
