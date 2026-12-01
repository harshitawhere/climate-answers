"""Disk cache for embeddings so re-running ingestion doesn't spend free-tier quota."""

import hashlib
import json
import math
import sqlite3
import time
from pathlib import Path

MAX_TEXTS = 60  # free tier: 100 embedding requests (texts) per minute
MAX_TOKENS = 20_000  # free tier: 30,000 tokens per minute; estimate is words × 1.5
PAUSE_S = 61  # between batches, so each minute holds at most one batch
WAIT_S = 65  # free tier counts each text as a request: 100 per minute
RETRIES = 3


class EmbedCache:
    def __init__(self, path: Path, sleep=time.sleep):
        self.sleep = sleep
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path))
        self.db.execute("create table if not exists emb (key text primary key, vec text not null)")

    @staticmethod
    def _key(model: str, task: str, text: str) -> str:
        return hashlib.sha256(f"{model}|{task}|{text}".encode()).hexdigest()

    def get_or_embed(self, llm, texts: list[str], task: str, model: str) -> list[list[float]]:
        keys = [self._key(model, task, t) for t in texts]
        found = {}
        for k in keys:
            row = self.db.execute("select vec from emb where key = ?", (k,)).fetchone()
            if row:
                found[k] = json.loads(row[0])
        todo = [(k, t) for k, t in zip(keys, texts) if k not in found]
        for n, batch in enumerate(_batches(todo)):  # commit each batch, so a quota error keeps earlier work
            if n:
                self.sleep(PAUSE_S)
            vectors = self._embed_with_retry(llm, [t for _, t in batch], task)
            with self.db:
                for (k, _), v in zip(batch, vectors):
                    self.db.execute("insert or replace into emb values (?, ?)", (k, json.dumps(v)))
                    found[k] = v
        return [found[k] for k in keys]

    def _embed_with_retry(self, llm, texts: list[str], task: str) -> list[list[float]]:
        from app.llm import LLMBusy

        for attempt in range(RETRIES + 1):
            try:
                return llm.embed(texts, task)
            except LLMBusy:
                if attempt == RETRIES:
                    raise
                print(f"embedding quota reached; waiting {WAIT_S}s")
                self.sleep(WAIT_S)


def _estimate_tokens(text: str) -> int:
    return math.ceil(len(text.split()) * 1.5)


def _batches(todo: list[tuple[str, str]]) -> list[list[tuple[str, str]]]:
    batches, current, tokens = [], [], 0
    for item in todo:
        t = _estimate_tokens(item[1])
        if current and (len(current) == MAX_TEXTS or tokens + t > MAX_TOKENS):
            batches.append(current)
            current, tokens = [], 0
        current.append(item)
        tokens += t
    if current:
        batches.append(current)
    return batches
