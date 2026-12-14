"""Check public MP4 headers without downloading videos."""

import csv
import subprocess
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlsplit

from collect import ROOT, _write


def _check(url):
    if urlsplit(url).hostname != "rfe-video-ns.akamaized.net":
        return [url, "unchecked", "", ""]
    r = subprocess.run(["curl", "-sIL", "--max-time", "15", url], capture_output=True, check=False)
    lines = (
        r.stdout.decode(errors="replace").strip().rsplit("\r\n\r\n", 1)[-1].splitlines()
        if not r.returncode
        else []
    )
    fields = dict(line.lower().split(": ", 1) for line in lines if ": " in line)
    return [
        url,
        lines[0].split()[1] if lines else "error",
        fields.get("content-type", ""),
        fields.get("content-length", ""),
    ]


if __name__ == "__main__":
    with (ROOT / "pages.csv").open(encoding="utf-8-sig") as f:
        links = sorted(
            {r["candidate"] for r in csv.DictReader(f) if r["candidate"].endswith(".mp4")}
        )
    with ThreadPoolExecutor(4) as pool:
        _write("video.csv", "candidate http type bytes", pool.map(_check, links))
