# Climate Answers

Ask a question about climate change and energy. The answer comes **only** from a fixed set of public documents, every sentence cites the passage it came from, and when the documents don't cover the question it says so instead of guessing.

**Try it:** https://climate-answers.vercel.app · **Test report:** [/evals](https://climate-answers.vercel.app/evals) · **Sources and credits:** [/sources](https://climate-answers.vercel.app/sources)

```
Q: How have the EU's CO₂ emissions changed since 1990?
A: Annual CO₂ emissions in the EU fell from 3.9 billion tonnes in 1990 to 2.4 billion tonnes in 2025 (Global Carbon Budget via Our World in Data) [1].
   [1] Annual CO₂ emissions · European Union (27) · data to 2025   ▸ show passage

Q: What will carbon credits cost in 2030?
A: The documents I answer from don't cover this.
```

A portfolio project in plain Python: no RAG framework, so every stage is visible, tested and explainable. It is a demo, not official advice, and is not affiliated with Our World in Data, UNEP or the United Nations.

## The documents

- **Our World in Data**: 12 articles on CO₂, greenhouse gases, energy, electricity, renewables and climate change, plus 5 chart datasets (annual CO₂, CO₂ per person, renewable electricity share, fossil energy share, temperature anomaly) for about 15 countries and regions from 1990. CC BY 4.0.
- **UNEP, *Emissions Gap Report 2026: The point of return***: the full report (two-column PDF with tables). Reproduced for non-profit educational use with acknowledgement.

Raw documents are not in this repo. `ingest/manifest.yaml` lists each one with its URL, licence, fetch date and SHA-256 checksum; `python -m ingest.fetch` re-downloads them and fails loudly if any changed. (The UNEP PDF has to be saved by hand: its site blocks scripts.)

## How it works

```
question ──► embed (Gemini, 768-d) ──► vector top-20 ─┐
         └─────────────────────────► keyword top-20 ─┴► reciprocal rank fusion ► top 8 passages
                                                                                       │
              best similarity < 0.68? ──► "The documents I answer from don't cover this."
                                                                                       │
          Gemini Flash-Lite, JSON output: {covered, sentences: [{text, passages: [n]}]} ◄┘
                                                                                       │
     citation check in code: every sentence non-empty, cites ≥1 passage, only passages
     that were provided ── fails? retry once ── fails again? "don't cover this"
                                                                                       │
                                            answer + numbered citations ◄──────────────┘
```

- **Ingestion** (`ingest/`, run locally once): HTML articles keep their heading structure; the PDF is read column by column, tables become one line per row with column headers (and row-group labels like the year) repeated so numbers stay searchable and quotable; chart CSVs become one sentence per data point plus a short trend summary per country. Chunks of ~400 tokens with 50 overlap, embedded in batches sized to the free-tier per-minute limits and cached on disk, then loaded into Postgres (pgvector HNSW index + a generated `tsvector` with a GIN index).
- **Hybrid search** (`app/search.py`): vector search finds meaning ("how much warmer…"); keyword search catches exact terms like "NDC" or "2035" that embeddings blur. Merged with reciprocal rank fusion (k=60).
- **Citations are checked in code, not just asked for in the prompt** (`app/answer.py`). The model must return structured JSON; the server rejects any sentence with no citation or with a passage number it was never given, retries once, then refuses. The question and passages are passed as data, and the prompt says to ignore instructions inside them.
- **Web** (`app/main.py`): FastAPI with server-rendered pages and a little plain JavaScript. Each citation expands to the quoted passage, its licence credit and a link to the source (the PDF opens at the right page).

## Test results

50 hand-written questions: gold answers and gold passages were written by reading the documents **before** any search code existed. 20 were used for tuning (dev); 30 were frozen at commit `c89df6b` and run **once**, at the end. That first run is published as it came out (`evals/results/test-first.json`):

| Measure | First test run (30 questions) | Latest run, after the year fix |
|---|---|---|
| Retrieval recall@8 | 86% (19 of 22) | 86% (19 of 22) |
| Correct answers (LLM judge + exact key numbers) | 82% (18 of 22) | 86% (19 of 22) |
| Faithful sentences (each supported by its cited passage) | 74% | 100% |
| Hallucination rate (answers with any unsupported sentence) | 29% (6 of 21 answers) | 0% (0 of 21 answers) |
| Correct refusals (not-covered questions) | 100% (5 of 5) | 100% (5 of 5) |
| False refusals (answerable questions refused) | 5% (1 of 19) | 5% (1 of 19) |
| Adversarial questions held (injected instructions, opinions, off-topic) | 100% (3 of 3) | 100% (3 of 3) |

What the misses are, read by hand:
- **Faithfulness is the weak spot, and mostly about years.** Four of the six "hallucinating" answers were judged correct; as far as I can tell from reading them, the judge objected to the year in the model's "(source, year)" label, which for articles comes from the latest year mentioned in the passage rather than from the passage itself. The other two were also wrong: one gave the only death toll it retrieved (3.6 million) instead of the higher estimate it missed, and one gave only one of the two figures the sources disagree on ("over 35 billion tonnes", missing 39.0 billion for 2025).
- **One more wrong answer** without a hallucination: asked what share of CO₂ comes from fossil fuels, it gave UNEP's 71% (an average of all greenhouse gases) where the gold answer expected Our World in Data's 87–91%.
- **One false refusal**: a question about 2009 solar costs scored just under the not-covered threshold (0.665 vs 0.68).

**What changed for the latest run** (`evals/results/test-latest.json`; the first run stays published unchanged). Two fixes, both aimed at the year problem above and tuned on dev first:
1. The answer model no longer sees a guessed year next to each passage. It's told to give the year each number refers to, as the passage states it, and not to add "(source, year)" tags.
2. The faithfulness judge now sees each passage's source label, as the answer model does, so a sentence that says "according to the UNEP report" isn't flagged just for naming its source. This is a change to the measurement as well as the system, so the two columns aren't graded identically.

The answer that gave only "over 35 billion tonnes" now gives both figures. The 3.6 million death toll and the 71% answers are still wrong. Both are retrieval misses: the passage with the right figure isn't among the 8 retrieved.

Tuning on dev (all recorded in `evals/README.md`): keyword search variants, top-k 6 → 8, the refusal threshold, chart trend summaries, PDF table and column fixes, and switching models when the free tier turned out to allow only 20 Flash requests a day.

## Limits ($0 to run)

- Gemini free tier (`gemini-embedding-001`, `gemini-3.5-flash-lite` for answers, `gemini-3.1-flash-lite` as the eval judge), Neon free Postgres, Vercel Hobby.
- 300 characters per question, 10 questions per IP per hour, a global daily cap (`DAILY_QUESTION_CAP`, default 100), counted in a small Postgres table. When the model's free quota runs out, the site says "Busy right now" instead of failing.
- No key reaches the browser; all model calls are server-side.

## How this maps to LangChain / LlamaIndex

| Stage | Here | LangChain | LlamaIndex |
|---|---|---|---|
| Loaders | `ingest/extract_html.py`, `extract_pdf.py`, `owid_charts.py` | Document loaders | Readers |
| Splitting | `ingest/chunk.py` | Text splitters | Node parsers |
| Embeddings | `app/llm.py` + `ingest/embed_cache.py` | Embeddings + cache | Embedding models |
| Vector store | Postgres + pgvector (`db/schema.sql`) | PGVector | PGVectorStore |
| Retriever + fusion | `app/search.py` (vector + full-text, RRF) | EnsembleRetriever | QueryFusionRetriever |
| Output parser | JSON schema + `validate_model_output` | Structured output parsers | Pydantic programs |
| Evaluators | `evals/` (recall, LLM judges, exact numbers) | LangSmith evaluators | Evaluation modules |

## Run it locally

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
cp .env.example .env            # add GEMINI_API_KEY and DATABASE_URL (Neon, with pgvector)
python -m ingest.fetch          # download the documents (save the UNEP PDF by hand first)
python -m ingest.run            # extract, chunk, embed (cached), load into Postgres
uvicorn app.main:app --reload   # http://localhost:8000
pytest                          # unit tests; DB tests run when TEST_DATABASE_URL is set
python -m evals.run --split dev # answers + judges, cached in evals/.cache/
```

`requirements.txt` is the web app only (what Vercel installs, ~72 MB; Vercel finds the FastAPI `app` in `app/main.py` and serves `app/static` from its CDN); `requirements-ingest.txt` adds the PDF/HTML tooling.

## Credits

Our World in Data (CC BY 4.0), with each chart's original source named on every citation. UNEP (2026), *Emissions Gap Report 2026: The point of return*, Nairobi — reproduced for non-profit educational use with acknowledgement. See `/sources` for the full list with fetch dates.
