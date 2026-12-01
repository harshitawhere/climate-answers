import json

from app.models import AnswerSentence, AskResponse, Citation
from evals.judge import CachedLLM, judge_correct, judge_faithful
from evals.run import write_results
from evals.schema import EvalItem


class FakeLLM:
    def __init__(self, out):
        self.out, self.calls = out, 0

    def generate_json(self, model, system, user, schema):
        self.calls += 1
        return self.out


RESP = AskResponse(True, [AnswerSentence("Emissions were 39 billion tonnes in 2025 (OWID).", [1])],
                   [Citation(1, "T", "u", "H", None, 2025, "quote", "credit", passage_id="s:0001")])
ITEM = EvalItem("t1", "test", "answerable", "How much CO2?", "About 39 billion tonnes in 2025.", ["39"])


def test_judge_cache_avoids_second_call(tmp_path):
    fake = FakeLLM({"correct": True, "reason": "matches"})
    llm = CachedLLM(fake, tmp_path)
    assert judge_correct(llm, "judge-model", ITEM, RESP) == {"correct": True, "reason": "matches"}
    assert judge_correct(CachedLLM(fake, tmp_path), "judge-model", ITEM, RESP)["correct"] is True
    assert fake.calls == 1


def test_judge_faithful_sends_full_cited_passage(tmp_path):
    class Spy(FakeLLM):
        def generate_json(self, model, system, user, schema):
            self.user = user
            return super().generate_json(model, system, user, schema)

    spy = Spy({"unsupported_sentence_indexes": []})
    out = judge_faithful(CachedLLM(spy, tmp_path), "judge-model", RESP, {"s:0001": "Full passage text: 39.0 billion tonnes in 2025."})
    assert out == {"unsupported_sentence_indexes": []}
    assert "Full passage text: 39.0 billion tonnes in 2025." in spy.user


def test_test_first_never_overwritten(tmp_path):
    write_results(tmp_path, "test", {"run": 1})
    write_results(tmp_path, "test", {"run": 2})
    assert json.loads((tmp_path / "test-first.json").read_text()) == {"run": 1}
    assert json.loads((tmp_path / "test-latest.json").read_text()) == {"run": 2}
    write_results(tmp_path, "dev", {"run": 3})
    assert not (tmp_path / "dev-first.json").exists()


def test_busy_model_waits_and_retries(tmp_path):
    from app.llm import LLMBusy

    class BusyOnce(FakeLLM):
        def generate_json(self, model, system, user, schema):
            self.calls += 1
            if self.calls == 1:
                raise LLMBusy("per-minute quota")
            return self.out

    waits = []
    llm = CachedLLM(BusyOnce({"correct": True, "reason": "ok"}), tmp_path, sleep=waits.append)
    assert judge_correct(llm, "m", ITEM, RESP)["correct"] is True
    assert waits == [65]


def test_faithfulness_judge_sees_source_labels(tmp_path):
    class Spy(FakeLLM):
        def generate_json(self, model, system, user, schema):
            self.system, self.user = system, user
            return super().generate_json(model, system, user, schema)

    spy = Spy({"unsupported_sentence_indexes": []})
    judge_faithful(CachedLLM(spy, tmp_path), "m", RESP, {"s:0001": "Full passage text."}, {"s:0001": "UNEP Emissions Gap Report 2026 · page 41"})
    assert "(source: UNEP Emissions Gap Report 2026 · page 41)" in spy.user
    assert "Naming the source shown for a passage counts as supported" in spy.system
