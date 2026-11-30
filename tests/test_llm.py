import math
from types import SimpleNamespace

import pytest
from google.genai import errors

from app.llm import GeminiLLM, LLMBusy, LLMError


class FakeModels:
    def __init__(self, fail=None, text='{"ok": true}'):
        self.embed_calls = []
        self.gen_calls = []
        self.fail = fail
        self.text = text

    def embed_content(self, model, contents, config):
        if self.fail:
            raise self.fail
        self.embed_calls.append((model, list(contents), config))
        return SimpleNamespace(embeddings=[SimpleNamespace(values=[3.0, 4.0] + [0.0] * 766) for _ in contents])

    def generate_content(self, model, contents, config):
        if self.fail:
            raise self.fail
        self.gen_calls.append((model, contents, config))
        return SimpleNamespace(text=self.text)


def llm(models):
    return GeminiLLM(api_key="k", embed_model="emb", client=SimpleNamespace(models=models))


def test_embed_normalises_to_unit_length():
    v = llm(FakeModels()).embed(["a"], "query")[0]
    assert len(v) == 768
    assert math.isclose(math.sqrt(sum(x * x for x in v)), 1.0)


def test_embed_batches_by_100():
    m = FakeModels()
    out = llm(m).embed([f"t{i}" for i in range(250)], "document")
    assert len(m.embed_calls) == 3 and len(out) == 250
    assert m.embed_calls[0][2].task_type == "RETRIEVAL_DOCUMENT"
    assert m.embed_calls[0][2].output_dimensionality == 768


def test_query_task_type():
    m = FakeModels()
    llm(m).embed(["q"], "query")
    assert m.embed_calls[0][2].task_type == "RETRIEVAL_QUERY"


def test_429_raises_llm_busy():
    with pytest.raises(LLMBusy):
        llm(FakeModels(fail=errors.ClientError(429, {"error": {"message": "quota"}}))).embed(["a"], "query")


def test_other_api_error_raises_llm_error():
    with pytest.raises(LLMError):
        llm(FakeModels(fail=errors.ServerError(500, {"error": {"message": "boom"}}))).generate_json("m", "s", "u", {})


def test_generate_json_parses_and_sets_config():
    m = FakeModels(text='{"covered": false, "sentences": []}')
    out = llm(m).generate_json("answer-model", "SYSTEM", "USER", {"type": "object"})
    assert out == {"covered": False, "sentences": []}
    model, contents, config = m.gen_calls[0]
    assert model == "answer-model" and contents == "USER"
    assert config.system_instruction == "SYSTEM" and config.response_mime_type == "application/json"


def test_generate_json_bad_json_raises_llm_error():
    with pytest.raises(LLMError):
        llm(FakeModels(text="not json")).generate_json("m", "s", "u", {})


def test_503_overloaded_raises_llm_busy():
    with pytest.raises(LLMBusy):
        llm(FakeModels(fail=errors.ServerError(503, {"error": {"message": "high demand"}}))).embed(["a"], "query")
