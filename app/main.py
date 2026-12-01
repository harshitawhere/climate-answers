"""Web app: the question page, the ask API, the test report and the sources list."""

import json
import logging
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import psycopg
import yaml
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from app import db
from app.answer import CREDITS, answer_question
from app.config import load_settings
from app.limits import PostgresStore, check_and_count
from app.llm import GeminiLLM, LLMBusy

ROOT = Path(__file__).resolve().parent.parent
HERE = Path(__file__).resolve().parent
FOOTER = "Answers come only from these documents · not official advice · Credits"
MAX_CHARS = 300
BUSY = "Busy right now, please try again in a minute"
EXAMPLES = [
    "How have the EU's CO₂ emissions changed since 1990?",
    "What is the European Union's 2035 target in its new NDC?",
    "How much has fossil fuel use grown since 1950?",
    "What share of the world's electricity comes from renewables?",
    "What will carbon credits cost in 2030?",
]
METRICS = [
    ("recall_at_k", "Retrieval recall", "a passage with the answer was among those retrieved"),
    ("correctness", "Correct answers", "matches the hand-written answer, with every key number"),
    ("faithfulness", "Faithful sentences", "each sentence is supported by the passages it cites"),
    ("hallucination_rate", "Hallucination rate", "answers containing any unsupported sentence (lower is better)"),
    ("correct_refusal", "Correct refusals", "questions the documents don't cover were refused"),
    ("false_refusal", "False refusals", "answerable questions wrongly refused (lower is better)"),
    ("adversarial_pass", "Adversarial pass", "tricks and injected instructions were not followed"),
]
log = logging.getLogger("climate-answers")


class AskBody(BaseModel):
    question: str = ""


def _clean(question: str) -> str:
    q = question.strip()
    if not any(ch.isalnum() for ch in q):
        raise HTTPException(400, "Please type a question")
    if len(q) > MAX_CHARS:
        raise HTTPException(400, "Please keep questions under 300 characters")
    return q


def _client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for", "")
    return forwarded.split(",")[0].strip() or (request.client.host if request.client else "unknown")


def _read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def create_app(get_settings=load_settings, connect=db.connect, answer=answer_question,
               make_store=PostgresStore, make_llm=None, check_limit=None) -> FastAPI:
    app = FastAPI(title="Climate Answers", docs_url=None, redoc_url=None, openapi_url=None)
    app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
    templates = Jinja2Templates(directory=HERE / "templates")
    make_llm = make_llm or (lambda s: GeminiLLM(s.gemini_api_key, s.embed_model))

    @app.get("/", response_class=HTMLResponse)
    def index(request: Request):
        return templates.TemplateResponse(request, "index.html", {"examples": EXAMPLES})

    @app.post("/api/ask")
    def ask(body: AskBody, request: Request):
        question = _clean(body.question)
        conn = None
        try:
            settings = get_settings()
            conn = connect(settings.database_url)
            limiter = check_limit or (lambda store, ip, now: check_and_count(
                store, ip, now, settings.ip_hourly_cap, settings.daily_question_cap))
            verdict = limiter(make_store(conn), _client_ip(request), datetime.now(timezone.utc))
            if not verdict.allowed:
                msg = ("Daily question limit reached, please come back tomorrow" if verdict.reason == "daily"
                       else "You've asked a lot of questions this hour, please try again later")
                return JSONResponse({"detail": msg}, status_code=429, headers={"Retry-After": str(verdict.retry_after_s)})
            result = answer(question, conn=conn, llm=make_llm(settings), settings=settings)
            return asdict(result)
        except (LLMBusy, psycopg.OperationalError) as e:
            log.warning("busy: %s %s", type(e).__name__, getattr(e, "sqlstate", "") or "")  # class only: no URL or key
            raise HTTPException(503, BUSY)
        except HTTPException:
            raise
        except Exception:
            log.exception("ask failed")
            raise HTTPException(500, "Something went wrong, please try again")
        finally:
            if conn is not None and hasattr(conn, "close"):
                conn.close()

    @app.get("/evals", response_class=HTMLResponse)
    def evals(request: Request):
        results = ROOT / "evals" / "results"
        first, latest = _read_json(results / "test-first.json"), _read_json(results / "test-latest.json")
        return templates.TemplateResponse(request, "evals.html", {"first": first, "latest": latest, "metrics": METRICS})

    @app.get("/sources", response_class=HTMLResponse)
    def sources(request: Request):
        entries = yaml.safe_load((ROOT / "ingest" / "manifest.yaml").read_text())["sources"]
        for e in entries:
            e["credit"] = CREDITS[e["kind"]]
        return templates.TemplateResponse(request, "sources.html", {"sources": entries})

    return app


app = create_app()
