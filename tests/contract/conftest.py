import os

import pytest

URL = os.environ.get("TEST_DATABASE_URL")


@pytest.fixture
def conn():
    if not URL:
        pytest.skip("TEST_DATABASE_URL not set")
    from app.db import apply_schema, connect

    c = connect(URL)
    with c.cursor() as cur:
        cur.execute("drop table if exists chunks, sources, rate_counters cascade")
    c.commit()
    apply_schema(c)
    yield c
    c.close()
