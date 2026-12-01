import pytest

from app.db import text_search, vector_search
from ingest.load import load
from ingest.types import Chunk, SourceEntry

pytestmark = pytest.mark.db

SRC = SourceEntry(id="s1", kind="pdf", title="T", url="https://example.org", licence="L", sha256="x", fetched_at="2026-12-01")


def chunk(i, text):
    return Chunk(f"s1:{i:04d}", "s1", "pdf", "T", "https://example.org", "H", None, 3, 2025, text)


def unit(i):
    v = [0.0] * 768
    v[i] = 1.0
    return v


def test_keyword_only_match_is_found(conn):
    load(conn, [SRC], [chunk(0, "Countries submitted a new NDC in 2025."), chunk(1, "Solar power is cheap.")], [unit(0), unit(1)])
    assert [p.id for p in text_search(conn, "NDC", 20)] == ["s1:0000"]
    near = vector_search(conn, unit(1), 20)
    assert near[0].id == "s1:0001" and abs(near[0].similarity - 1.0) < 1e-6
    assert near[0].page == 3 and near[0].year == 2025
