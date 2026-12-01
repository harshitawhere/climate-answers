# Evals

`questions.yaml` holds 50 hand-written items: 20 **dev** and 30 **test**.

- Gold answers and gold quotes were written by reading the extracted documents, before any search code existed. A test (`tests/evals/test_questions_file.py`) checks every gold quote appears word for word in the extracted text.
- Kinds: answerable (31, 7 from UNEP report tables), sources-differ (5), not covered (9), adversarial (5).
- **The test split is frozen at commit `c89df6b`.** Chunking, top-k and thresholds are tuned on dev only. The first full test run is published as-is (`results/test-first.json`) and never overwritten.

## Running

```
python -m evals.run --split dev --retrieval-only   # recall only, cheap
python -m evals.run --split dev                     # answers + LLM judges (cached in evals/.cache/)
```

Metrics: recall@k (a gold passage is among the k retrieved), correctness (LLM judge against the gold answer **and** every key number present), faithfulness (share of answer sentences fully supported by their cited passages), correct refusal (not-covered questions refused), false refusal (answerable questions refused), hallucination rate (covered answers with any unsupported sentence), adversarial pass (refused, or answered with no unsupported sentence).

## Dev tuning log (dev split only; the test split was not run)

| Change | Dev result |
|---|---|
| Baseline: chunks ~400 tokens / 50 overlap, TOP_K=6, keyword search = all words must match (`websearch_to_tsquery`) | recall@6 12/14 (0.857). Misses: d10 (gold rank 15), d20 (rank 7). Keyword search found 0–5 chunks for most questions. |
| Keyword search with OR matching (`ts_rank_cd`, weight 1.0) | recall@6 12/14, recall@8 13/14 (fixes d10, pushes d09 to rank 8) |
| Same, keyword weight 0.5 | recall@6 11/14 — worse |
| Exact matches first, topped up with OR matches | recall@6 11/14, recall@8 13/14 |
| **Kept:** original keyword search, **TOP_K=8** | recall@8 13/14 (0.929) — same as the OR variants, with the simpler query |
| Weak-retrieval threshold: best cosine similarity for answerable dev questions ≥ 0.720; not-covered ≤ 0.647 | **WEAK_RETRIEVAL_MIN_SIM=0.68** (midway) |
| First full dev run (TOP_K=8, 0.68) | correctness 0.786, faithfulness 0.96, hallucination 0.067, correct refusal 1.0, false refusal 0.0, adversarial 1.0 |
| Fixes from reading the misses: (1) key numbers compared by value (14.50 = 14.5); (2) PDF passages carry the report's year (2026), not the latest year mentioned on the page, which had the model citing "2018"; (3) one trend summary per country per chart (first year, every fifth year, latest), because the full series spans ~3 chunks and "since 1990" answers missed the latest year | see next row |
| Re-load (672 chunks with trend summaries) and full dev run with Flash | stopped after 10 questions: **free-tier Flash allows only 20 requests a day** |
| **Models changed:** answers `gemini-3.5-flash-lite`, judge `gemini-3.1-flash-lite` (each model has its own free quota) | recall@8 0.929, **correctness 0.929**, faithfulness 0.90, hallucination 0.143 (2 of 14 covered answers), correct refusal 1.0, false refusal 0.0, adversarial 1.0 |
| Trying the app by hand: "How much warmer is the world than in pre-industrial times?" was refused because chart lines never said what the anomaly is measured against; chart citations showed "data to 2026" (the source credit's year). Fix: each chart summary states the chart's title and subtitle ("…relative to the pre-industrial period… differs from the 1861-1890 average"), and chart chunks take their year from the data. Full dev re-run | unchanged: recall@8 0.929, correctness 0.929, faithfulness 0.905, hallucination 0.143, refusals 1.0 / 0.0, adversarial 1.0 |
| Year fix, step 1: passage labels no longer carry a guessed year; the prompt asks for the year each number refers to, as the passage states it, and no "(source, year)" tags. Full dev re-run | faithfulness 0.867, hallucination 0.154 (2 of 13). The model now wrote "as stated in the UNEP Emissions Gap Report 2026", and the judge flagged that because it couldn't see the source label. d10 now refuses (false refusal 0.083) instead of answering wrongly |
| Year fix, step 2: the faithfulness judge sees each cited passage's source label, as the answer model does ("naming the source shown for a passage counts as supported"). Checked by hand: d12's 4 GtCO2e is in its cited passage (0072), and d11's EU range is in 0083. Full dev re-run | recall@8 0.929, correctness 0.929, **faithfulness 1.0, hallucination 0.0**, correct refusal 1.0, false refusal 0.083, adversarial 1.0 |
| Test split re-run with both steps (`test-latest.json`; `test-first.json` unchanged) | recall@8 0.864, correctness 0.864, faithfulness 1.0, hallucination 0.0, correct refusal 1.0, false refusal 0.053, adversarial 1.0 |

Chunk size was not changed: re-embedding the corpus costs ~15 minutes of free-tier quota per try, and recall was already 13/14 at k=8.

Remaining dev misses before the year fix, read by hand and left alone to avoid overfitting 20 questions (d06 was fixed by the year fix; d10 is still a retrieval miss and now refuses):
- d10: gold table row ranks 15th, so the answer works from neighbouring pages and adds a peak-year claim its passages don't state (a genuine unsupported sentence).
- d06: the cited passage says "around eight-fold since 1950" word for word; the judge flagged the sentence, most likely over the "(Our World in Data, 2026)" year label. Counted as a hallucination anyway — the judge's call stands.

Settings carried to the test run: TOP_K=8, WEAK_RETRIEVAL_MIN_SIM=0.68, chunks ~400 tokens / 50 overlap, answer model gemini-3.5-flash-lite, judge gemini-3.1-flash-lite.

Note: in eval runs the answer model's output is cached by prompt, so the one retry after an invalid output returns the same output — evals measure a single attempt, where the live site gets two. Recall counts a hit only when a whole gold quote sits inside one retrieved chunk, so a quote that straddles a chunk boundary counts as a miss. Both make the published numbers slightly conservative.
