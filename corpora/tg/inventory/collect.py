"""Collect public metadata only. Run from a checkout with curl installed."""

import csv
import html
import json
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote, urljoin, urlsplit

ROOT = Path(__file__).resolve().parent
REV = "3b05a4bb89104c21643081250729595347d1188e"
API = "https://huggingface.co/api/datasets/"
TREE = API + "Peacockery/tajik-asr-corpus-v3/tree/" + REV + "/version%3D0/corpus%3Dyoutube-"


def _get(url):
    result = subprocess.run(
        [
            "curl",
            "-sL",
            "--max-time",
            "22",
            "--retry",
            "1",
            "--max-filesize",
            "8000000",
            "-w",
            "\\n%{http_code}",
            quote(url, safe=":/@?=&%+_-"),
        ],
        capture_output=True,
        check=False,
    )
    body, _, code = result.stdout.decode(errors="replace").rpartition("\n")
    return code if not result.returncode else "error", body


def _write(name, columns, rows):
    with (ROOT / name).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(columns.split())
        writer.writerows(rows)


def _inspect(row):
    group, name, url, _, _, hours, extra = row
    if hours:
        url = TREE + name + "?recursive=true"
    elif "huggingface.co/" in url:
        url = API + name
    code, body = _get(url)
    if code != "200" and extra and "youtube.com" not in extra:
        url = extra
        code, body = _get(url)
    base = [group, name, url, code, hours]
    files, links = [], []
    status, note = "unavailable", ""
    if code == "200" and hours:
        for obj in json.loads(body):
            if obj["type"] == "file":
                files.append([name, obj["path"], obj["size"], obj.get("lfs", {}).get("oid", "")])
        status, note = "youtube_rights_hold", str(len(files))
    elif code == "200" and url.startswith(API):
        obj = json.loads(body)
        status = "request_access" if obj.get("gated") else "review_terms"
        if name == "google/fleurs":
            status = "evaluation_only"
        if name.startswith("Peacockery/"):
            status = "mixed_sources_hold"
        licenses = [x for x in obj["tags"] if x.startswith("license:")]
        if "license:cc-by-nc-4.0" in licenses:
            status = "noncommercial_excluded"
        note = " ".join([obj["sha"], *licenses])
    elif code == "200":
        status = "page_only"
        for href in re.findall(r'href="([^"]+)"', body):
            link = urljoin(url, html.unescape(href)).split("#")[0]
            domain = urlsplit(link).hostname
            if domain == "www.ozodi.org" and "/a/" in link and link.endswith(".html"):
                links.append(link)
            if domain == "radiotoj.tj" and re.fullmatch(r"https://radiotoj.tj/\?p=\d+", link):
                links.append(link)
        if name == "Mozilla Common Voice":
            status = "review_terms"
        note = str(len(set(links)))
    return [*base, status, note], files, sorted(set(links))


def _episode(pair):
    page, sources = pair
    code, body = _get(page)
    title = re.search("<title[^>]*>(.*?)</title>", body, re.S | re.I)
    title = " ".join(html.unescape(title[1]).split()) if title else ""
    media = set(re.findall(r'<source[^>]+src="(https://[^"?]+\.(?:mp3|mp4))', body))
    ids = set(re.findall(r"youtube.com/embed/([\w-]{11})", body)) - {"zy1ibh566SU"}
    if "radiotoj.tj" in page:
        media.update("https://www.youtube.com/watch?v=" + key for key in ids)
    best = sorted(media, key=lambda x: ("_hq.mp3" not in x, ".mp3" not in x, len(x), x))
    return [" / ".join(sorted(sources)), page, code, title, best[0] if best else ""]


def _main():
    with (ROOT.parent / "resources.ru.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))[1:]
    index, shards, pages = [], [], {}
    with ThreadPoolExecutor(5) as pool:
        for item, files, links in pool.map(_inspect, rows):
            index.append(item)
            shards.extend(files)
            for link in links:
                pages.setdefault(link, set()).add(item[1])
        _write("sources.csv", "group name checked_url http hours status detail", index)
        _write("shards.csv", "label path bytes sha256", shards)
    with ThreadPoolExecutor(3) as pool:
        episodes = list(pool.map(_episode, sorted(pages.items())))
    _write("pages.csv", "sources page http title candidate", episodes)


if __name__ == "__main__":
    _main()
