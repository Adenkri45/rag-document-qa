# Sprint 1 — Production RAG v2 (Dec 10–23, 2026)

## Baseline (v1, May 2026)
- PDF -> 500-word chunks, 50-word overlap (src/document_loader.py)
- Sentence-BERT all-MiniLM-L6-v2, 384-d embeddings (src/embedder.py)
- FAISS IndexFlatIP, cosine similarity, top-k=3 (src/vector_store.py)
- Groq Llama 3.3 70B for grounded answers (src/generator.py)
- FastAPI (/upload, /ask, /health) + Streamlit chat UI

## Current limitations
- requirements.txt was empty, so a fresh setup could not be reproduced from the repo alone
- Retrieval is dense-only (FAISS), no BM25 / hybrid search and no reranking
- No evaluation: no retrieval recall, faithfulness, latency or cost numbers
- Vector store is in-memory only, no persistent store
- No tests, no Dockerfile, no CI, no deployed demo

## Sprint 1 plan
1. Eval set + eval script (20 questions, retrieval recall, faithfulness, latency, cost)
2. Hybrid search: BM25 + FAISS
3. Reranking + better citations
4. Dockerfile + tests
5. Deploy + latency / cost logging
6. README with eval results, architecture and demo

This file is a working note, not the final README. Eval results will be added to the README at the end of the sprint.
