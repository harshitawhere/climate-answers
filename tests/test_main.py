import json

import psycopg
import pytest
from fastapi.testclient import TestClient

from app.answer import NOT_COVERED
from app.config import Settings
from app.limits import LimitResult, MemoryStore
from app.llm import LLMBusy
from app.main import FOOTER, create_app
from app.models import AnswerSentence, AskResponse, Citation

SECRET_KEY = "AIza-SECRET-test-key"
DB_URL = "postgresql://user:SECRETPW@host/db"
SETTINGS = Settings(gemini_api_key=SECRET_KEY, database_url=DB_URL)
RESP = AskResponse(True, [AnswerSentence("Emissions were 3.2 billion tonnes in 2025 (OWID, 2025).", [1])],
                   [Citation(1, "Annual CO₂ emissions", "https://ourworldindata.org/grapher/x?country=IND", "India", None, 2025,
                             "India · Annual CO₂ emissions · 2025 · 3.2 billion tonnes", "CC BY 4.0, Our World in Data", "c:1")])


def client(answer=lambda q, **kw: RESP, connect=lambda url: object(), limit=None):
    store = MemoryStore()
    app = create_app(get_settings=lambda: SETTINGS, connect=connect, answer=answer,
                     make_store=lambda conn: store, make_llm=lambda s: object(),
                     check_limit=limit)
    return TestClient(app, raise_server_exceptions=False)


def test_ask_returns_response_shape():
    r = client().post("/api/ask", json={"question": "How much CO2 does India emit?"})
    assert r.status_code == 200
    body = r.json()
    assert body["covered"] is True and body["message"] is None
    assert body["sentences"] == [{"text": RESP.sentences[0].text, "citation_ids": [1]}]
    c = body["citations"][0]
    assert {"id", "title", "url", "section", "page", "year", "quote", "credit"} <= set(c)


def test_empty_question_400():
    r = client().post("/api/ask", json={"question": ""})
    assert r.status_code == 400 and r.json()["detail"] == "Please type a question"


@pytest.mark.parametrize("q", ["   \n\t ", "🌍🔥🌍", "?!…"])
def test_whitespace_or_emoji_only_question_400(q):
    r = client().post("/api/ask", json={"question": q})
    assert r.status_code == 400 and r.json()["detail"] == "Please type a question"


def test_301_chars_400():
    r = client().post("/api/ask", json={"question": "a" * 301})
    assert r.status_code == 400 and r.json()["detail"] == "Please keep questions under 300 characters"
    assert client().post("/api/ask", json={"question": "  " + "a" * 300 + "  "}).status_code == 200


def test_limit_429_has_retry_after():
    r = client(limit=lambda store, ip, now: LimitResult(False, "ip", 120)).post("/api/ask", json={"question": "CO2?"})
    assert r.status_code == 429 and r.headers["Retry-After"] == "120"


def test_llm_busy_503():
    def busy(q, **kw):
        raise LLMBusy("quota")
    r = client(answer=busy).post("/api/ask", json={"question": "CO2?"})
    assert r.status_code == 503 and r.json()["detail"] == "Busy right now, please try again in a minute"


def test_unexpected_error_500_without_details():
    def boom(q, **kw):
        raise RuntimeError("secret internal detail")
    r = client(answer=boom).post("/api/ask", json={"question": "CO2?"})
    assert r.status_code == 500 and "secret internal detail" not in r.text


def test_db_down_503_but_sources_and_evals_200():
    def down(url):
        raise psycopg.OperationalError("connection refused")
    c = client(connect=down)
    r = c.post("/api/ask", json={"question": "CO2?"})
    assert r.status_code == 503 and r.json()["detail"] == "Busy right now, please try again in a minute"
    assert c.get("/sources").status_code == 200
    assert c.get("/evals").status_code == 200
    assert c.get("/").status_code == 200


def test_no_secret_in_html():
    c = client()
    for path in ("/", "/sources", "/evals", "/static/app.js"):
        text = c.get(path).text
        assert SECRET_KEY not in text and "SECRETPW" not in text and "DATABASE_URL" not in text


def test_footer_copy_exact():
    assert FOOTER == "Answers come only from these documents · not official advice · Credits"
    html = client().get("/").text
    assert "Answers come only from these documents · not official advice ·" in html
    assert 'href="/sources">Credits</a>' in html


def test_index_has_five_examples_one_not_covered():
    html = client().get("/").text
    assert html.count('class="example"') == 5
    assert "carbon credits cost in 2030" in html


def test_sources_shows_credits():
    html = client().get("/sources").text
    assert "CC BY 4.0, Our World in Data" in html
    assert "© UNEP. Reproduced for non-profit educational use with acknowledgement." in html
    assert "Emissions Gap Report 2026" in html


def test_not_covered_message_passes_through():
    r = client(answer=lambda q, **kw: AskResponse(False, [], [], NOT_COVERED)).post("/api/ask", json={"question": "Carbon credit price?"})
    assert r.json() == {"covered": False, "sentences": [], "citations": [], "message": NOT_COVERED}


def test_busy_paths_are_logged_without_secrets(caplog):
    def down(url):
        raise psycopg.OperationalError("connection to host failed for user neondb_owner")
    with caplog.at_level("WARNING", logger="climate-answers"):
        client(connect=down).post("/api/ask", json={"question": "CO2?"})
    assert "busy: OperationalError" in caplog.text
    assert "SECRETPW" not in caplog.text and SECRET_KEY not in caplog.text
