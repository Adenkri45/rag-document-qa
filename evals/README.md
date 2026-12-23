# Evals

A fixed 20-question eval set, so retrieval changes can be compared
instead of guessed at.

- `sample_document.txt` — a short support handbook used as the corpus.
- `questions.jsonl` — 20 questions. Each one has an expected answer,
  expected keywords, and a `relevant_phrase` that must appear in a
  retrieved chunk for that question to count as a hit.
- `run_eval.py` — chunks the sample document, retrieves the top-k
  chunks for each question, and reports the metrics below.

## Run it

```bash
python evals/run_eval.py
python evals/run_eval.py --k 3 --output evals/results.json
python evals/run_eval.py --backend faiss   # real embeddings + FAISS
python evals/run_eval.py --backend hybrid --rerank  # rerank top 10 -> top 3
python evals/run_eval.py --generate        # also score generated answers
```

No API key or model download is needed for the default run. The
default backend tries the real FAISS pipeline from `src/` first and
falls back to a small TF-IDF retriever if those dependencies are not
installed. The output always names the backend that produced the
numbers, so a TF-IDF baseline is never mistaken for a FAISS result.

## Metrics

- **Recall@k** — fraction of questions where the relevant phrase is
  in the top-k retrieved chunks. The app retrieves top-3 by default,
  so k=3 is the default here too.
- **MRR** — mean reciprocal rank of the first relevant chunk. Higher
  means the right chunk is ranked earlier, not just present.
- **Latency** — mean and median retrieval time per question, in ms.
- **Answer keyword coverage** (`--generate` only) — fraction of the
  expected keywords present in the generated answer. This is a cheap
  faithfulness proxy, not a substitute for reading the answers.
- **Estimated cost** (`--generate` only) — estimated tokens, priced
  with `--price-per-1k-tokens` if you pass your provider's rate.
  Provider pricing changes, so no price is hard-coded here.

## Notes

The app chunks uploaded PDFs at 500 words. The sample document is
short, so the eval chunks at 60 words by default; at 500 words the
whole document would be one or two chunks and recall@3 would tell us
nothing. Use `--chunk-words 500` when evaluating a longer document.

Baseline first, then change one thing at a time — hybrid search,
then reranking — and re-run this same eval after each change.

Results so far (TF-IDF fallback path, k=3): baseline recall@3 0.95 /
MRR 0.875; hybrid BM25+TF-IDF 0.95 / 0.90; hybrid + rerank
(lexical fallback, no cross-encoder installed) 0.95 / 0.90. The one
miss, q11, is a chunk-boundary problem: the relevant sentence is
split across two chunks, so no single chunk contains the full
relevant phrase. Reranking cannot fix that; better chunking
(sentence-aware splits) is the likely fix.

Update: sentence-aware chunking (pack whole sentences up to the word
budget, overlap carries trailing whole sentences) fixed q11 on the
same 20 questions: hybrid + rerank recall@3 0.95 -> 1.00, MRR
0.90 -> 0.975, 12 chunks, no misses. The sentence splitter must not
break decimals (99.9, WCAG 2.2, TLS 1.3) -- an early version did,
and recall dropped to 0.85.
