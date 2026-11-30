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
