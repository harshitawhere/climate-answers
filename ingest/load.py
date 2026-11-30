"""Replace the whole corpus in Postgres in one transaction."""

from pgvector import Vector

from ingest.types import Chunk, SourceEntry

DIM = 768


def load(conn, sources: list[SourceEntry], chunks: list[Chunk], vectors: list[list[float]]) -> int:
    if len(chunks) != len(vectors):
        raise ValueError("chunks and vectors differ in length")
    for v in vectors:
        if len(v) != DIM:
            raise ValueError(f"expected {DIM}-dimensional vectors, got {len(v)}")
    with conn.transaction():
        with conn.cursor() as cur:
            cur.execute("delete from chunks")
            cur.execute("delete from sources")
            cur.executemany(
                "insert into sources (id, kind, title, url, licence, fetched_at, sha256) values (%s, %s, %s, %s, %s, %s, %s)",
                [(s.id, s.kind, s.title, s.url, s.licence, s.fetched_at, s.sha256) for s in sources],
            )
            cur.executemany(
                "insert into chunks (id, source_id, kind, title, url, heading, anchor, page, year, text, embedding)"
                " values (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                [(c.id, c.source_id, c.kind, c.title, c.url, c.heading, c.anchor, c.page, c.year, c.text, Vector(v))
                 for c, v in zip(chunks, vectors)],
            )
    return len(chunks)
