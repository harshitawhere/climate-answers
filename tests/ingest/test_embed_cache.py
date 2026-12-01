from ingest.embed_cache import EmbedCache


class CountingLLM:
    def __init__(self):
        self.calls = []

    def embed(self, texts, task):
        self.calls.append(list(texts))
        return [[float(len(t))] * 768 for t in texts]


def test_cache_hit_skips_embedding(tmp_path):
    cache, llm = EmbedCache(tmp_path / "e.sqlite"), CountingLLM()
    first = cache.get_or_embed(llm, ["aa", "bbb"], "document", "m1")
    second = cache.get_or_embed(llm, ["aa", "bbb", "c"], "document", "m1")
    assert llm.calls == [["aa", "bbb"], ["c"]]
    assert second[:2] == first and second[2][0] == 1.0


def test_cache_key_includes_model_and_task(tmp_path):
    cache, llm = EmbedCache(tmp_path / "e.sqlite"), CountingLLM()
    cache.get_or_embed(llm, ["aa"], "document", "m1")
    cache.get_or_embed(llm, ["aa"], "query", "m1")
    cache.get_or_embed(llm, ["aa"], "document", "m2")
    assert len(llm.calls) == 3


def test_cache_persists_on_disk(tmp_path):
    llm = CountingLLM()
    EmbedCache(tmp_path / "e.sqlite").get_or_embed(llm, ["aa"], "document", "m1")
    EmbedCache(tmp_path / "e.sqlite").get_or_embed(llm, ["aa"], "document", "m1")
    assert len(llm.calls) == 1


def test_partial_progress_survives_quota_error(tmp_path):
    class FailSecond(CountingLLM):
        def embed(self, texts, task):
            if self.calls:
                raise RuntimeError("quota")
            return super().embed(texts, task)

    cache, llm = EmbedCache(tmp_path / "e.sqlite", sleep=lambda s: None), FailSecond()
    texts = [f"t{i}" for i in range(150)]
    try:
        cache.get_or_embed(llm, texts, "document", "m1")
    except RuntimeError:
        pass
    again = CountingLLM()
    cache.get_or_embed(again, texts, "document", "m1")
    assert again.calls[0][0] == texts[60] and sum(len(c) for c in again.calls) == 90


def test_busy_waits_a_minute_and_retries(tmp_path):
    from app.llm import LLMBusy

    class BusyOnce(CountingLLM):
        busy = True

        def embed(self, texts, task):
            if self.busy:
                self.busy = False
                raise LLMBusy("per-minute quota")
            return super().embed(texts, task)

    waits = []
    out = EmbedCache(tmp_path / "e.sqlite", sleep=waits.append).get_or_embed(BusyOnce(), ["aa"], "document", "m1")
    assert waits == [65] and len(out) == 1


def test_busy_gives_up_after_retries(tmp_path):
    import pytest

    from app.llm import LLMBusy

    class AlwaysBusy(CountingLLM):
        def embed(self, texts, task):
            raise LLMBusy("daily quota")

    waits = []
    with pytest.raises(LLMBusy):
        EmbedCache(tmp_path / "e.sqlite", sleep=waits.append).get_or_embed(AlwaysBusy(), ["aa"], "document", "m1")
    assert len(waits) == 3


def test_batches_respect_text_and_token_budgets_and_pause_between(tmp_path):
    from ingest.embed_cache import MAX_TEXTS, PAUSE_S

    waits, llm = [], CountingLLM()
    long_text = "word " * 2000  # ~3,000 estimated tokens
    texts = [f"short {i}" for i in range(MAX_TEXTS + 5)] + [long_text + str(i) for i in range(12)]
    EmbedCache(tmp_path / "e.sqlite", sleep=waits.append).get_or_embed(llm, texts, "document", "m1")
    assert [len(c) for c in llm.calls] == [MAX_TEXTS, 5 + 6, 6]  # 20k-token budget fits 6 long texts
    assert waits == [PAUSE_S] * 2
