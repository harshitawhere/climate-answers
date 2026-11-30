# Evals

`questions.yaml` holds 50 hand-written items: 20 **dev** and 30 **test**.

- Gold answers and gold quotes were written by reading the extracted documents, before any search code existed. A test (`tests/evals/test_questions_file.py`) checks every gold quote appears word for word in the extracted text.
- Kinds: answerable (31, 7 from UNEP report tables), sources-differ (5), not covered (9), adversarial (5).
- **The test split is frozen at commit `c89df6b`.** Chunking, top-k and thresholds are tuned on dev only. The first full test run is published as-is (`results/test-first.json`) and never overwritten.
