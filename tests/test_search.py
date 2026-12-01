from app.models import Passage
from app.search import hybrid_search, rrf


def p(id, sim=None):
    return Passage(id, "s", "article", "T", "u", "H", None, 2024, f"text {id}", sim)


def test_rrf_merges_and_orders():
    assert [i for i, _ in rrf([["a", "b"], ["b", "c"]])][0] == "b"


def test_rrf_single_list_keeps_order():
    assert [i for i, _ in rrf([["x", "y", "z"]])] == ["x", "y", "z"]


class FakeLLM:
    def embed(self, texts, task):
        assert task == "query"
        return [[0.1] * 768 for _ in texts]


def test_hybrid_returns_top_k_and_best_similarity():
    vec = lambda conn, v, n: [p("a", 0.81), p("b", 0.74), p("c", 0.60)]
    txt = lambda conn, q, n: [p("d"), p("b")]
    passages, best = hybrid_search(None, FakeLLM(), "q", 2, vector_search=vec, text_search=txt)
    assert [x.id for x in passages] == ["b", "a"]
    assert passages[0].similarity == 0.74
    assert best == 0.81


def test_hybrid_with_no_matches():
    passages, best = hybrid_search(None, FakeLLM(), "q", 6, vector_search=lambda *a: [], text_search=lambda *a: [])
    assert passages == [] and best == 0.0
