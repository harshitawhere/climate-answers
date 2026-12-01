import pytest

from app.limits import PostgresStore

pytestmark = pytest.mark.db


def test_pg_store_resets_after_expiry(conn):
    store = PostgresStore(conn)
    assert store.incr("k", 60) == 1
    assert store.incr("k", 60) == 2
    with conn.cursor() as cur:
        cur.execute("update rate_counters set expires_at = now() - interval '1 second' where key = 'k'")
    conn.commit()
    assert store.incr("k", 60) == 1
