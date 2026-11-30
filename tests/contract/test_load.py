import pytest

from ingest.load import load
from ingest.types import Chunk, SourceEntry

pytestmark = pytest.mark.db

SRC = SourceEntry(id="s1", kind="article", title="T", url="https://example.org", licence="CC BY 4.0", sha256="abc", fetched_at="2026-11-30")


def chunk(i, text, heading="Heading"):
    return Chunk(f"s1:{i:04d}", "s1", "article", "T", "https://example.org", heading, None, None, 2025, text)


def vec(x):
    return [x] + [0.0] * 767


def test_load_replaces_atomically(conn):
    load(conn, [SRC], [chunk(0, "first")], [vec(1.0)])
    load(conn, [SRC], [chunk(0, "second"), chunk(1, "third")], [vec(1.0), vec(0.5)])
    with conn.cursor() as cur:
        cur.execute("select text from chunks order by id")
        assert [r[0] for r in cur.fetchall()] == ["second", "third"]


def test_tsv_generated(conn):
    load(conn, [SRC], [chunk(0, "body text", heading="Methane lifetime")], [vec(1.0)])
    with conn.cursor() as cur:
        cur.execute("select id from chunks where tsv @@ websearch_to_tsquery('english', 'methane')")
        assert cur.fetchone()[0] == "s1:0000"


def test_vector_dimension_enforced(conn):
    with pytest.raises(Exception):
        load(conn, [SRC], [chunk(0, "x")], [[1.0] * 767])


def test_column_rejects_wrong_dimension(conn):
    from pgvector import Vector

    load(conn, [SRC], [], [])
    with pytest.raises(Exception, match="768"):
        with conn.cursor() as cur:
            cur.execute(
                "insert into chunks (id, source_id, kind, title, url, text, embedding) values ('x', 's1', 'article', 'T', 'u', 't', %s)",
                (Vector([1.0] * 767),),
            )
    conn.rollback()
