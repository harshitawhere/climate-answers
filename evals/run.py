"""Run the eval set against the live index.

Usage: python -m evals.run --split dev|test [--retrieval-only]
Writes evals/results/<split>-latest.json; the first test run is also kept as test-first.json, never overwritten.
"""

import argparse
import datetime as dt
import json
from pathlib import Path

from app.answer import _label, answer_question
from app.config import load_settings
from app.db import connect
from app.llm import GeminiLLM
from app.search import hybrid_search
from evals.judge import CachedLLM, judge_correct, judge_faithful
from evals.metrics import numbers_present, recall_at_k, summarise
from evals.schema import load_eval_items
from ingest.embed_cache import EmbedCache
from ingest.run import load_dotenv

RESULTS = Path(__file__).resolve().parent / "results"
QUERY_CACHE = Path(__file__).resolve().parent / ".cache" / "queries.sqlite"


def write_results(results_dir: Path, split: str, payload: dict) -> None:
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, ensure_ascii=False)
    (results_dir / f"{split}-latest.json").write_text(text)
    first = results_dir / "test-first.json"
    if split == "test" and not first.exists():
        first.write_text(text)


class _QueryCachedLLM(CachedLLM):
    """Also caches query embeddings, so re-runs spend no embedding quota."""

    def __init__(self, llm, model: str):
        super().__init__(llm)
        self.queries, self.model = EmbedCache(QUERY_CACHE), model

    def embed(self, texts, task):
        return self.queries.get_or_embed(self.llm, texts, task, self.model)


def run(split: str, retrieval_only: bool) -> dict:
    settings = load_settings()
    llm = _QueryCachedLLM(GeminiLLM(settings.gemini_api_key, settings.embed_model), settings.embed_model)
    conn = connect(settings.database_url)
    results = []
    for item in [i for i in load_eval_items() if i.split == split]:
        passages, best = hybrid_search(conn, llm, item.question, settings.top_k)
        row = {"id": item.id, "kind": item.kind, "question": item.question, "best_similarity": round(best, 4),
               "retrieved": [p.id for p in passages], "recall": recall_at_k(item, passages),
               "covered": None, "answer": None, "n_sentences": 0, "correct": None, "unsupported": None}
        if not retrieval_only:
            resp = answer_question(item.question, conn=conn, llm=llm, settings=settings,
                                   search=lambda *_: (passages, best))
            row.update(covered=resp.covered, answer=" ".join(s.text for s in resp.sentences),
                       n_sentences=len(resp.sentences),
                       citations=[{"id": c.id, "passage_id": c.passage_id} for c in resp.citations])
            if resp.covered:
                texts = {p.id: p.text for p in passages}
                labels = {p.id: _label(p) for p in passages}
                row["unsupported"] = judge_faithful(llm, settings.judge_model, resp, texts, labels)["unsupported_sentence_indexes"]
                if item.kind in ("answerable", "conflict"):
                    verdict = judge_correct(llm, settings.judge_model, item, resp)
                    row["correct"] = verdict["correct"] and numbers_present(row["answer"], item.key_numbers)
                    row["judge_reason"] = verdict["reason"]
        results.append(row)
        print(f"{item.id:4} recall={row['recall']!s:5} best={best:.3f} covered={row['covered']!s:5} correct={row['correct']}")
    summary = summarise([r for r in results if r["covered"] is not None] if not retrieval_only else
                        [{**r, "covered": False} for r in results])
    if retrieval_only:
        summary = {"n": len(results), "recall_at_k": summary["recall_at_k"]}
    return {
        "split": split,
        "run_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "retrieval_only": retrieval_only,
        "settings": {"answer_model": settings.answer_model, "judge_model": settings.judge_model,
                     "embed_model": settings.embed_model, "top_k": settings.top_k,
                     "weak_retrieval_min_sim": settings.weak_retrieval_min_sim},
        "summary": summary,
        "items": results,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--retrieval-only", action="store_true")
    args = ap.parse_args()
    load_dotenv()
    payload = run(args.split, args.retrieval_only)
    if args.retrieval_only:
        (RESULTS / f"{args.split}-retrieval.json").parent.mkdir(parents=True, exist_ok=True)
        (RESULTS / f"{args.split}-retrieval.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        write_results(RESULTS, args.split, payload)
    print(json.dumps(payload["summary"], indent=2))


if __name__ == "__main__":
    main()
