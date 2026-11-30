"""Download the corpus once and pin it with SHA-256 checksums.

Usage:
  python -m ingest.fetch --record   # first time: download and write checksums into the manifest
  python -m ingest.fetch            # later: verify (download only what's missing)
"""

import argparse
import datetime as dt
import hashlib
import time
from collections.abc import Callable
from pathlib import Path

import yaml

from ingest.types import ChartSpec, SourceEntry

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "ingest" / "manifest.yaml"
RAW_DIR = ROOT / "corpus" / "raw"
USER_AGENT = "climate-answers/0.1 (portfolio demo)"
EXT = {"article": "html", "pdf": "pdf", "chart": "csv"}


class ManualDownloadNeeded(Exception):
    def __init__(self, path: Path, url: str):
        super().__init__(f"This site blocks automated downloads. Download {url} in your browser and save it as {path}")


class ChecksumMismatch(Exception):
    def __init__(self, source_id: str):
        super().__init__(f"Checksum mismatch for source '{source_id}': the document changed since it was recorded")
        self.source_id = source_id


def load_manifest(path: Path = MANIFEST) -> list[SourceEntry]:
    data = yaml.safe_load(Path(path).read_text())
    entries = []
    for s in data["sources"]:
        chart = ChartSpec(**s["chart"]) if s.get("chart") else None
        entries.append(
            SourceEntry(
                id=s["id"], kind=s["kind"], title=s["title"], url=s["url"], licence=s["licence"],
                sha256=s.get("sha256"), fetched_at=s.get("fetched_at"), chart=chart,
                manual=bool(s.get("manual")),
            )
        )
    return entries


def httpx_get(url: str) -> bytes:
    import httpx

    r = httpx.get(url, headers={"User-Agent": USER_AGENT}, follow_redirects=True, timeout=60)
    r.raise_for_status()
    return r.content


def raw_paths(entry: SourceEntry, raw_dir: Path) -> list[tuple[str, Path]]:
    """(url, path) pairs to download for a source. Charts also need their metadata."""
    main = raw_dir / f"{entry.id}.{EXT[entry.kind]}"
    if entry.kind == "chart":
        base = f"https://ourworldindata.org/grapher/{entry.chart.slug}"
        return [(f"{base}.csv?useColumnShortNames=false", main), (f"{base}.metadata.json", raw_dir / f"{entry.id}.metadata.json")]
    return [(entry.url, main)]


def checksum(files: list[Path]) -> str:
    h = hashlib.sha256()
    for f in files:
        h.update(f.read_bytes())
    return h.hexdigest()


def fetch_all(
    manifest_path: Path = MANIFEST,
    raw_dir: Path = RAW_DIR,
    get: Callable[[str], bytes] = httpx_get,
    record: bool = False,
    delay_s: float = 1.0,
) -> dict[str, Path]:
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    data = yaml.safe_load(Path(manifest_path).read_text())
    by_id = {s["id"]: s for s in data["sources"]}
    out: dict[str, Path] = {}
    missing_manual: list[ManualDownloadNeeded] = []
    for entry in load_manifest(manifest_path):
        pairs = raw_paths(entry, raw_dir)
        files = [p for _, p in pairs]
        have_all = all(p.exists() for p in files)
        if entry.manual:
            if not have_all:
                missing_manual.append(ManualDownloadNeeded(files[0], entry.url))
                continue
        elif not (have_all and entry.sha256 and checksum(files) == entry.sha256):
            for url, path in pairs:
                path.write_bytes(get(url))
                if delay_s:
                    time.sleep(delay_s)
        digest = checksum(files)
        if record:
            by_id[entry.id]["sha256"] = digest
            by_id[entry.id]["fetched_at"] = dt.date.today().isoformat()
        elif entry.sha256 and digest != entry.sha256:
            raise ChecksumMismatch(entry.id)
        out[entry.id] = files[0]
    if record:
        Path(manifest_path).write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True))
    if missing_manual:
        raise missing_manual[0]
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", action="store_true")
    args = ap.parse_args()
    paths = fetch_all(record=args.record)
    for sid, p in paths.items():
        print(f"{sid}: {p.name} ({p.stat().st_size // 1024} KB)")
