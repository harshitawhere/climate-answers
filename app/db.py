"""Postgres access: connection, schema, and the two search queries."""

from pathlib import Path

import psycopg
from pgvector.psycopg import register_vector

SCHEMA = Path(__file__).resolve().parent.parent / "db" / "schema.sql"


def connect(url: str) -> psycopg.Connection:
    conn = psycopg.connect(url, connect_timeout=10)
    with conn.cursor() as cur:
        cur.execute("create extension if not exists vector")
    conn.commit()
    register_vector(conn)
    return conn


def apply_schema(conn: psycopg.Connection) -> None:
    with conn.cursor() as cur:
        cur.execute(SCHEMA.read_text())
    conn.commit()


_COLUMNS = "id, source_id, kind, title, url, heading, page, year, text, anchor"


def vector_search(conn, query_vec: list[float], n: int):
    from pgvector import Vector

    from app.models import Passage

    with conn.cursor() as cur:
        cur.execute(f"select {_COLUMNS}, 1 - (embedding <=> %s) as sim from chunks order by embedding <=> %s limit %s",
                    (Vector(query_vec), Vector(query_vec), n))
        return [Passage(*row[:9], similarity=row[10], anchor=row[9]) for row in cur.fetchall()]


def text_search(conn, question: str, n: int):
    from app.models import Passage

    with conn.cursor() as cur:
        cur.execute(f"select {_COLUMNS} from chunks, websearch_to_tsquery('english', %s) q"
                    " where tsv @@ q order by ts_rank_cd(tsv, q) desc limit %s", (question, n))
        return [Passage(*row[:9], anchor=row[9]) for row in cur.fetchall()]
