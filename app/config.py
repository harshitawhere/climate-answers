"""Settings read from environment variables. Secrets never have defaults."""

import os
from collections.abc import Mapping
from dataclasses import dataclass

# Google's rolling aliases (2026-11-30). Override with ANSWER_MODEL / JUDGE_MODEL / EMBED_MODEL
# after checking the current free-tier names with client.models.list().
DEFAULT_ANSWER_MODEL = "gemini-3.5-flash-lite"  # free tier Flash allows only 20 requests a day
DEFAULT_JUDGE_MODEL = "gemini-3.1-flash-lite"  # a different model, so judging has its own quota
DEFAULT_EMBED_MODEL = "gemini-embedding-001"

REQUIRED = ("GEMINI_API_KEY", "DATABASE_URL")


@dataclass(frozen=True)
class Settings:
    gemini_api_key: str
    database_url: str
    answer_model: str = DEFAULT_ANSWER_MODEL
    judge_model: str = DEFAULT_JUDGE_MODEL
    embed_model: str = DEFAULT_EMBED_MODEL
    top_k: int = 8  # tuned on dev: recall 12/14 at 6, 13/14 at 8
    daily_question_cap: int = 100
    ip_hourly_cap: int = 10
    weak_retrieval_min_sim: float = 0.68  # tuned on dev: answerable ≥ 0.720, not covered ≤ 0.647


def load_settings(env: Mapping[str, str] = os.environ) -> Settings:
    missing = [name for name in REQUIRED if not env.get(name)]
    if missing:
        raise ValueError(f"Missing required environment variables: {', '.join(missing)}")
    return Settings(
        gemini_api_key=env["GEMINI_API_KEY"],
        database_url=env["DATABASE_URL"],
        answer_model=env.get("ANSWER_MODEL") or DEFAULT_ANSWER_MODEL,
        judge_model=env.get("JUDGE_MODEL") or DEFAULT_JUDGE_MODEL,
        embed_model=env.get("EMBED_MODEL") or DEFAULT_EMBED_MODEL,
        top_k=int(env.get("TOP_K") or 8),
        daily_question_cap=int(env.get("DAILY_QUESTION_CAP") or 100),
        ip_hourly_cap=int(env.get("IP_HOURLY_CAP") or 10),
        weak_retrieval_min_sim=float(env.get("WEAK_RETRIEVAL_MIN_SIM") or 0.68),
    )
