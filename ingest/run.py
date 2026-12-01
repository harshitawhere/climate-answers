"""Build the search index: verify corpus → extract → chunk → embed (cached) → load.

Usage: python -m ingest.run   (reads GEMINI_API_KEY, DATABASE_URL, EMBED_MODEL from .env / environment)
"""

import json
from collections import Counter
from pathlib import Path

from app.config import load_settings
from app.db import apply_schema, connect
from app.llm import GeminiLLM
from ingest.chunk import chunk_sections
from ingest.embed_cache import EmbedCache
from ingest.extract_html import extract_article
from ingest.extract_pdf import extract_pdf
from ingest.fetch import RAW_DIR, fetch_all, load_manifest
from ingest.load import load
from ingest.owid_charts import chart_sections, chart_summaries
from ingest.types import Section

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / ".cache" / "embeddings.sqlite"


def load_dotenv(path: Path = ROOT / ".env") -> None:
    import os

    if path.exists():
        for line in path.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip())


def extract_all(raw_dir: Path = RAW_DIR) -> list[Section]:
    sections: list[Section] = []
    for e in load_manifest():
        if e.kind == "article":
            sections += extract_article(e, (raw_dir / f"{e.id}.html").read_text())
        elif e.kind == "pdf":
            sections += extract_pdf(e, raw_dir / f"{e.id}.pdf")
        else:
            meta = json.loads((raw_dir / f"{e.id}.metadata.json").read_text())
            csv_text = (raw_dir / f"{e.id}.csv").read_text()
            sections += chart_sections(e, csv_text, meta) + chart_summaries(e, csv_text, meta)
    return sections


def main() -> None:
    load_dotenv()
    settings = load_settings()
    fetch_all(record=False)
    chunks = chunk_sections(extract_all())
    llm = GeminiLLM(settings.gemini_api_key, settings.embed_model)
    texts = [f"{c.title} — {c.heading}\n{c.text}" for c in chunks]
    vectors = EmbedCache(CACHE).get_or_embed(llm, texts, "document", settings.embed_model)
    conn = connect(settings.database_url)
    apply_schema(conn)
    n = load(conn, load_manifest(), chunks, vectors)
    for source, count in sorted(Counter(c.source_id for c in chunks).items()):
        print(f"{source}: {count} chunks")
    print(f"loaded {n} chunks")


if __name__ == "__main__":
    main()
