import pytest

from app.config import load_settings


def test_load_settings_requires_key_and_db():
    with pytest.raises(ValueError) as exc:
        load_settings({})
    assert "GEMINI_API_KEY" in str(exc.value)
    assert "DATABASE_URL" in str(exc.value)


def test_load_settings_defaults():
    s = load_settings({"GEMINI_API_KEY": "k", "DATABASE_URL": "postgres://x"})
    assert s.top_k == 8
    assert s.daily_question_cap == 100
    assert s.ip_hourly_cap == 10
    assert s.weak_retrieval_min_sim == 0.68


def test_load_settings_overrides():
    s = load_settings({"GEMINI_API_KEY": "k", "DATABASE_URL": "d", "TOP_K": "8", "ANSWER_MODEL": "m"})
    assert s.top_k == 8
    assert s.answer_model == "m"


def test_default_models_are_pinned_free_tier_names():
    s = load_settings({"GEMINI_API_KEY": "k", "DATABASE_URL": "postgresql://x"})
    assert (s.answer_model, s.judge_model, s.embed_model) == ("gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-embedding-001")
