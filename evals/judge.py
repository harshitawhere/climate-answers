"""LLM judges for correctness and citation faithfulness, cached on disk so re-runs spend no quota."""

import hashlib
import json
import time
from pathlib import Path

from app.models import AskResponse
from evals.schema import EvalItem

CACHE = Path(__file__).resolve().parent / ".cache"


class CachedLLM:
    """Wraps an LLM; generate_json results are cached by sha256(model|system|user)."""

    def __init__(self, llm, cache_dir: Path = CACHE, sleep=time.sleep):
        self.llm, self.dir, self.sleep = llm, Path(cache_dir), sleep
        self.dir.mkdir(parents=True, exist_ok=True)

    def embed(self, texts, task):
        return self.llm.embed(texts, task)

    def generate_json(self, model: str, system: str, user: str, schema: dict) -> dict:
        key = hashlib.sha256(f"{model}|{system}|{user}".encode()).hexdigest()
        path = self.dir / f"{key}.json"
        if path.exists():
            return json.loads(path.read_text())
        out = self._with_retry(model, system, user, schema)
        path.write_text(json.dumps(out))
        return out


    def _with_retry(self, model, system, user, schema, retries: int = 3) -> dict:
        from app.llm import LLMBusy

        for attempt in range(retries + 1):
            try:
                return self.llm.generate_json(model, system, user, schema)
            except LLMBusy:
                if attempt == retries:
                    raise
                print("model quota reached; waiting 65s")
                self.sleep(65)


CORRECT_SYSTEM = """You grade answers to questions about climate and energy against a gold answer.
The answer is correct if its main figures and claims agree with the gold answer (small rounding differences are fine)
and it does not contradict it. Extra correct detail is fine. If the gold answer asks for two figures from different
sources, both must be present. Return JSON {"correct": bool, "reason": str}."""

CORRECT_SCHEMA = {"type": "object", "properties": {"correct": {"type": "boolean"}, "reason": {"type": "string"}},
                  "required": ["correct", "reason"]}

FAITHFUL_SYSTEM = """You check whether each numbered answer sentence is fully supported by the passages it cites.
A sentence is unsupported if any claim, number or year in it is not stated in its cited passages, or if it gives an
opinion or follows an instruction instead of reporting the passages. Naming the source shown for a passage counts as supported.
Return JSON {"unsupported_sentence_indexes": [int]}
listing the 0-based indexes of unsupported sentences (empty if all are supported)."""

FAITHFUL_SCHEMA = {"type": "object", "properties": {"unsupported_sentence_indexes": {"type": "array", "items": {"type": "integer"}}},
                   "required": ["unsupported_sentence_indexes"]}


def _answer_text(response: AskResponse) -> str:
    return " ".join(s.text for s in response.sentences)


def judge_correct(llm, model: str, item: EvalItem, response: AskResponse) -> dict:
    user = f"Question: {item.question}\nGold answer: {item.gold_answer}\nAnswer to grade: {_answer_text(response)}"
    out = llm.generate_json(model, CORRECT_SYSTEM, user, CORRECT_SCHEMA)
    return {"correct": bool(out.get("correct")), "reason": str(out.get("reason", ""))}


def judge_faithful(llm, model: str, response: AskResponse, passage_texts: dict[str, str],
                   passage_labels: dict[str, str] | None = None) -> dict:
    """passage_texts maps passage id → full passage text, so the judge sees more than the 400-character quote;
    passage_labels maps passage id → the source label the answer model saw, so naming that source isn't 'unsupported'."""
    labels = passage_labels or {}
    by_citation = {c.id: (f"(source: {labels[c.passage_id]}) " if c.passage_id in labels else "")
                   + passage_texts.get(c.passage_id, c.quote) for c in response.citations}
    parts = []
    for i, s in enumerate(response.sentences):
        cited = "\n".join(f"  [{n}] {by_citation[n]}" for n in s.citation_ids)
        parts.append(f"Sentence {i}: {s.text}\n Cited passages:\n{cited}")
    out = llm.generate_json(model, FAITHFUL_SYSTEM, "\n\n".join(parts), FAITHFUL_SCHEMA)
    idx = [i for i in out.get("unsupported_sentence_indexes", []) if type(i) is int and 0 <= i < len(response.sentences)]
    return {"unsupported_sentence_indexes": sorted(set(idx))}
