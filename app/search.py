"""Hybrid search: vector and keyword results merged with reciprocal rank fusion."""

from app import db
from app.models import Passage

CANDIDATES = 20  # from each of vector and keyword search


def rrf(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: -kv[1])  # stable: ties keep first-seen order


def hybrid_search(conn, llm, question: str, top_k: int,
                  vector_search=db.vector_search, text_search=db.text_search) -> tuple[list[Passage], float]:
    """Top passages for the question, plus the best vector cosine similarity (for the weak-retrieval guard)."""
    [query_vec] = llm.embed([question], "query")
    by_vector = vector_search(conn, query_vec, CANDIDATES)
    by_text = text_search(conn, question, CANDIDATES)
    found = {p.id: p for p in by_text}
    found.update({p.id: p for p in by_vector})  # keep the similarity where we have one
    merged = rrf([[p.id for p in by_vector], [p.id for p in by_text]])
    best = max((p.similarity for p in by_vector if p.similarity is not None), default=0.0)
    return [found[i] for i, _ in merged[:top_k]], best
