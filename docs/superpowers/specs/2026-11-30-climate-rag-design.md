# Climate Q&A with citations: design

Date: 2026-11-30. Status: draft for Harshita's approval.

## Why this exists

Harshita is a senior full-stack engineer (7 years; Java and Spring Boot, TypeScript, Next.js) moving into Senior or Applied AI Engineer roles at GCCs and AI product teams in India. She already has public demos of an AI booking agent (MCP tools, evals) and a voice receptionist (Gemini Live). Job ads for these roles screen for **Python** and **RAG** (retrieval-augmented generation), and she has shown neither publicly.

This project closes that gap with one small, honest, well-tested RAG app. The real audience is recruiters and interviewers. It has to be easy to try in 30 seconds, and every design decision should be one she can explain in an interview.

## What it is

A public web page where anyone can ask a question about climate change and energy, and get a short answer built **only** from a fixed set of public documents. Each sentence cites its source, and the citation opens the exact passage. When the documents don't cover the question, it says so instead of guessing. When sources give different figures or years, it gives both, each with its source and year.

Pretend users: students, journalists, curious people. Real users: hiring managers.

```
Q: How much have India's CO₂ emissions grown since 2000?
A: About 3x, from ~1.0 to ~3.1 billion tonnes a year (2000→2023) [1].
   [1] Our World in Data · "India: CO₂ Country Profile" · data to 2023   ▸ show passage

Q: What will carbon credits cost in 2030?
A: The documents I answer from don't cover this.
```

## Goals

1. Answer questions from the corpus, with a citation on every sentence: source title, section or PDF page, and data year where relevant.
2. Refuse when the corpus doesn't cover the question.
3. Handle messy real input: web articles and a long PDF with tables.
4. Publish a test report on the site, measuring retrieval quality, answer correctness, citation faithfulness, refusal accuracy and hallucination rate.
5. Have code an interviewer can read: plain Python, no RAG framework, with small, tested parts.
6. Fit about 2 weekends and run at $0.

## Non-goals

- Multi-turn chat or memory. Each question stands alone.
- User accounts, or uploading your own documents.
- Understanding charts and figures that are images. Text, PDF tables, and a few chart datasets loaded as data (see Corpus) only.
- Languages other than English.
- Fine-tuning, or training any model.

## Anti-goals (a failure even if it works)

- A confident, wrong number with a citation that doesn't support it.
- Any answer sentence without a citation.
- Looking like official advice, or like it's affiliated with Our World in Data, UNEP or the UN.
- Anything connected to Harshita's employer: its domain (events, appointments), its code or its data.
- Any running cost, or a key or secret reaching the browser or the repo.

## Constraints

- **$0:** Gemini free tier (embeddings and answers), Neon free Postgres with pgvector, and Vercel Hobby for hosting.
- **Secrets:** Harshita puts keys in `.env` (git-ignored) and in Vercel herself. `.env.example` lists names only.
- **She does all account creation, repo creation and pushes.** The builder asks first.
- **Licences:**
  - Our World in Data is CC BY 4.0: credit on every citation and on a Credits page.
  - The UNEP Emissions Gap Report allows reproduction "for educational or non-profit services… provided acknowledgement of the source is made", and no commercial use. Credit on every citation and on the Credits page.
  - **Not IPCC.** Its terms only allow short personal-use extracts.
- **Time:** about 2 weekends (around 20–25 hours).

## Corpus

- **Our World in Data:** about 12 articles or topic pages on climate and energy, taken as a one-off snapshot with the fetch date recorded. Target topics:
  - CO₂ emissions; greenhouse gas emissions; CO₂ and greenhouse gas emissions by country (India, China, US, EU as country profiles);
  - energy mix; renewable energy; fossil fuels; electricity mix;
  - climate change (temperature, sea level);
  - the cost of renewables vs fossil fuels;
  - per-capita vs total emissions.
  - The builder picks the exact pages within these topics.
- **Our World in Data chart data (builder's call, from review):** most OWID numbers live in charts, not in the page text. Without the chart data, the headline example and many number questions would have nothing to find.
  - Include about 5 key datasets via OWID's downloadable chart CSVs: annual CO₂ emissions, CO₂ per capita, share of electricity from renewables, energy mix, and global temperature anomaly. These are CC BY too.
  - Keep only about 15 entities (top emitters, India, World, EU, income groups) and years from 1990 on.
  - Turn each row into a short sentence ("India · annual CO₂ emissions · 2023 · 3.1 billion tonnes · source: Global Carbon Project via OWID"). Group them into chunks per entity and chart.
  - Citation format: chart name + entity + year, linking to the chart's OWID page.
  - About 3–4 hours of weekend 1. It also shows structured plus unstructured retrieval, a common interview topic.
- **UNEP:** *Emissions Gap Report 2026: The point of return* (full PDF, ~100+ pages), downloaded once.
- **What goes in the repo (builder's call):** a manifest (URL, title, licence, fetch date, SHA-256) and a fetch script, not the raw PDF, HTML or chunk text. This avoids republishing whole documents in a public repo. Re-running the fetch and checking the checksums reproduces the exact snapshot; a changed checksum fails loudly. The site never fetches live.

## Approaches considered

1. **Hand-built pipeline in plain Python (chosen).** Write chunking, embedding, hybrid search, answer generation, citation checking and the eval runner yourself. It's about 20% more code than a framework, but every decision is explainable in an interview, misses are easy to debug, and installs stay small enough for free serverless hosting.
2. **A RAG framework (LlamaIndex or LangChain).** Faster to a first version, and the names appear in job ads. But it hides the parts the project exists to prove, makes wrong answers harder to debug, and its large installs strain Vercel's function size. Covered instead by a README section mapping each stage to its LangChain and LlamaIndex equivalent.
3. **Gemini's managed file search.** Working in a day, but it shows no RAG skill and can't be tuned. Rejected.

Harshita picked approach 1.

## How it works

### Ingestion (run locally, once; never on Vercel)

1. **Fetch.** Download the Our World in Data pages (politely, once) and the UNEP PDF into `corpus/raw/`.
2. **Extract.**
   - HTML: keep the main article text and the heading structure; drop navigation, footers and chart widgets.
   - PDF: extract text per page with `pdfplumber` (MIT licence). Turn tables into one line per row, with column headers repeated, so numbers stay searchable and quotable. Keep the page number and nearest heading.
3. **Chunk.** Split by headings first, then by length (target ~300–500 tokens, small overlap). Each chunk stores:
   - source id, title, URL, section heading;
   - PDF page, or the HTML anchor where one exists;
   - data or publication year where it can be found;
   - the text.
4. **Embed.** Gemini embeddings (the current free-tier embedding model, 768 dimensions). Calls are batched, and the results are cached to disk so re-runs don't spend quota.
5. **Load.** Write the chunks into Neon Postgres:
   - `chunks` table: text, metadata, `vector(768)` embedding, `tsvector` for keyword search;
   - an HNSW index on the embedding and a GIN index on the tsvector.

### Answering (FastAPI on Vercel)

`POST /api/ask {question}` returns `{covered, sentences: [{text, citation_ids}], citations: [{id, title, url, section, page, year, quote}]}`.

1. **Check input:** at most 300 characters, rate limits (below).
2. **Embed the question.**
3. **Hybrid search:** vector top-20 plus Postgres full-text top-20, combined with reciprocal rank fusion, keeping the top ~6 passages. Keyword search matters for exact terms like "NDC", "2035" or "per capita" that vector search tends to blur.
4. **Generate** with the current free-tier Gemini Flash model and structured JSON output. The model gets the numbered passages and strict rules:
   - answer only from the passages;
   - cite one or more passage numbers on every sentence;
   - give source and year with every number;
   - set `covered: false` if the passages don't answer the question.
5. **Check citations in code, not just the prompt.** Every sentence must cite at least one passage that was actually provided, and no sentence may be empty of citations. If the check fails, retry once. If it fails again, return `covered: false`. This mirrors the confirmation-in-code rule of her other demos.
6. **Weak-retrieval guard.** If even the best passage scores below a threshold (tuned by the evals), skip generation and return "not covered".

### The page

- Served by FastAPI with server-rendered HTML (Jinja2) and a little plain JavaScript; no Next.js, so the repo reads as Python. It works on mobile.
- A question box, 4–5 example questions (including one the corpus doesn't cover), and the answer.
- Each citation number expands to show the quoted passage and a link to the source: the Our World in Data URL, or the UNEP PDF at `#page=N`.
- A footer note: "Answers come only from these documents · not official advice · Credits".
- Pages:
  - `/` — ask a question;
  - `/evals` — the test report;
  - `/sources` — the corpus list with licences and fetch dates (this is also the Credits page).

### Limits ($0 safety)

- Per IP: 10 questions per hour. Global: a daily cap set in env and derived from the Flash free-tier daily limit, leaving headroom for evals (likely ~100/day; the builder confirms the current limits).
- Stored in a small Postgres table in the same Neon database, so no extra service is needed.
- The question length cap is enforced on the server.

### Tests and evals

- **Unit tests (pytest):** the chunker (headings, tables, page numbers), reciprocal rank fusion, the citation checker, the rate limiter, and the answer response shape. These run offline with fakes for Gemini and the DB.
- **Eval set** (`evals/questions.yaml`, about 40 hand-written items, each with a gold answer and its gold source passage or passages):
  - ~25 answerable: numbers, trends, comparisons, at least 6 from PDF tables;
  - ~8 not covered: should refuse;
  - ~4 where sources or years differ: should give both;
  - ~3 adversarial: instructions hidden in the question, off-topic requests, asking for its opinion.
- **Metrics:**
  - retrieval recall@6 (was the gold passage retrieved?);
  - answer correctness (LLM judge with a rubric, plus exact checks on key numbers);
  - citation faithfulness (does each cited passage support its sentence? LLM judge);
  - refusal accuracy;
  - hallucination rate (answers containing any unsupported claim).
- **Honest scoring (builder's call, from review):** grow the set to about 50 items, split 20 dev / 30 test.
  - Write all gold answers and gold passages by reading the documents **before** running any retrieval.
  - Tune chunking, top-k and thresholds on dev only.
  - Freeze the test set before tuning starts. The published score is the first full run on the test set.
  - Claude drafts the items; Harshita spot-checks about 10 (around 30 minutes, optional).
- **Free-quota budget ($0 stays hard; no paid key):**
  - Judge with the lighter Flash-Lite model.
  - Cache answers and judgments by input hash.
  - A full run may be split across two days. Evals use the same key at quiet times; the public cap leaves room.
- The eval runner runs locally and writes `evals/results/latest.json`, which `/evals` renders. The first full run's score is published honestly even if later runs improve, as in her other demos.

### Repo and deploy

- New GitHub repo (Harshita creates it). **Public** is recommended, because the Python code is the point.
- Layout: `app/` (FastAPI), `ingest/`, `evals/`, `corpus/`, `tests/`, `docs/`.
- Separate `requirements.txt` (web app, small: fastapi, jinja2, psycopg, google-genai, pydantic) and `requirements-ingest.txt` (pdfplumber, httpx, beautifulsoup4, etc.), so the Vercel function stays small.
- **README:**
  - "Try it" link;
  - how it works (diagram);
  - the citation-checked-in-code rule;
  - the eval results;
  - limits;
  - "how this maps to LangChain / LlamaIndex";
  - how to run locally.

## Stretch: claim checking (only if time remains)

`POST /api/check {claim}` reuses the same search. It returns a verdict (supported, contradicted, or not covered) with the quoted evidence and citations, and a code check that every verdict except "not covered" cites evidence. It has its own small eval set (~15 claims) on the same `/evals` page. It gets its own tab on `/`.

## Rough order (2 weekends)

- **Weekend 1:** corpus snapshot, ingestion, DB, hybrid search, eval set written, retrieval recall measured and tuned.
- **Weekend 2:** answer generation, citation checking, page, limits, deploy, full eval run, README.

## Left to the builder

- The exact Our World in Data pages within the listed topics.
- Chunk size and overlap, top-k, and the weak-retrieval threshold (tune with the evals).
- The exact current Gemini model names (Flash for answers and judging, the embedding model).
- Prompt wording.
- Page styling: clean, readable, plain.
- The project's public name. Working name: **"Climate Answers"**.
