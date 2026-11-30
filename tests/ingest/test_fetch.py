import hashlib

import pytest
import yaml

from ingest.fetch import ChecksumMismatch, fetch_all, load_manifest

MANIFEST = """
sources:
  - id: owid-a
    kind: article
    title: A
    url: https://example.org/a
    licence: CC BY 4.0
  - id: owid-chart
    kind: chart
    title: C
    url: https://example.org/grapher/c
    licence: CC BY 4.0
    chart: {slug: c, entities: [World], min_year: 2000}
"""


class FakeGet:
    def __init__(self, body=b"hello"):
        self.calls = []
        self.body = body

    def __call__(self, url):
        self.calls.append(url)
        return self.body + url.encode()


def write(tmp_path, text=MANIFEST):
    p = tmp_path / "manifest.yaml"
    p.write_text(text)
    return p


def test_load_manifest_parses_chart_spec(tmp_path):
    entries = load_manifest(write(tmp_path))
    assert entries[1].chart.slug == "c" and entries[1].chart.min_year == 2000


def test_fetch_records_checksum_when_record_true(tmp_path):
    m = write(tmp_path)
    get = FakeGet()
    fetch_all(m, tmp_path / "raw", get=get, record=True, delay_s=0)
    data = yaml.safe_load(m.read_text())["sources"]
    assert all(s["sha256"] and s["fetched_at"] for s in data)
    # chart source fetches csv + metadata
    assert any(u.endswith(".metadata.json") for u in get.calls)


def test_fetch_raises_on_checksum_mismatch(tmp_path):
    m = write(tmp_path)
    fetch_all(m, tmp_path / "raw", get=FakeGet(), record=True, delay_s=0)
    for f in (tmp_path / "raw").iterdir():
        f.unlink()
    with pytest.raises(ChecksumMismatch) as exc:
        fetch_all(m, tmp_path / "raw", get=FakeGet(b"changed"), record=False, delay_s=0)
    assert "owid-a" in str(exc.value)


def test_fetch_skips_existing_file_with_matching_checksum(tmp_path):
    m = write(tmp_path)
    fetch_all(m, tmp_path / "raw", get=FakeGet(), record=True, delay_s=0)
    get = FakeGet()
    paths = fetch_all(m, tmp_path / "raw", get=get, record=False, delay_s=0)
    assert get.calls == []
    assert paths["owid-a"].read_bytes().startswith(b"hello")


def test_checksum_covers_main_file(tmp_path):
    m = write(tmp_path)
    paths = fetch_all(m, tmp_path / "raw", get=FakeGet(), record=True, delay_s=0)
    data = {s["id"]: s for s in yaml.safe_load(m.read_text())["sources"]}
    assert data["owid-a"]["sha256"] == hashlib.sha256(paths["owid-a"].read_bytes()).hexdigest()


MANUAL = """
sources:
  - id: unep
    kind: pdf
    title: U
    url: https://example.org/u.pdf
    licence: UNEP
    manual: true
"""


def test_manual_source_is_never_downloaded(tmp_path):
    from ingest.fetch import ManualDownloadNeeded

    m = write(tmp_path, MANUAL)
    get = FakeGet()
    with pytest.raises(ManualDownloadNeeded) as exc:
        fetch_all(m, tmp_path / "raw", get=get, record=True, delay_s=0)
    assert get.calls == []
    assert "unep.pdf" in str(exc.value) and "https://example.org/u.pdf" in str(exc.value)


def test_manual_source_present_gets_recorded(tmp_path):
    m = write(tmp_path, MANUAL)
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "unep.pdf").write_bytes(b"%PDF")
    fetch_all(m, tmp_path / "raw", get=FakeGet(), record=True, delay_s=0)
    assert yaml.safe_load(m.read_text())["sources"][0]["sha256"]
