"""Disk cache for embeddings so re-running ingestion doesn't spend free-tier quota."""

import hashlib
import json
import sqlite3
import time
from pathlib import Path

BATCH = 100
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
        for i in range(0, len(todo), BATCH):  # commit each batch, so a quota error keeps earlier work
            batch = todo[i:i + BATCH]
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
