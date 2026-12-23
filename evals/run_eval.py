"""Run the 20-question retrieval eval for rag-document-qa.

Why this exists: before changing retrieval (hybrid search, reranking),
we need a fixed baseline we can compare against. The same questions
will be reused after each retrieval change, so the numbers stay
comparable.

Usage:
    python evals/run_eval.py
    python evals/run_eval.py --k 3 --output evals/results.json
    python evals/run_eval.py --backend faiss
    python evals/run_eval.py --backend hybrid  # BM25 + dense, RRF fusion
    python evals/run_eval.py --backend hybrid --rerank  # rerank top 10 -> top k
    python evals/run_eval.py --generate   # needs GROQ_API_KEY

The default backend is "auto": it tries the real FAISS + embedding
pipeline from src/, and falls back to a small stdlib TF-IDF retriever
if those dependencies are not installed. The fallback keeps the eval
runnable in CI with no model download and no API key, and the output
always says which backend produced the numbers.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TOKEN_RE = re.compile(r"[a-z0-9$%.]+")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


SENTENCE_RE = re.compile(r".*?(?:[.!?]+(?=\s|$)|$)")


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in SENTENCE_RE.findall(text.replace("\n", " ")) if s.strip()]


def chunk_document(text: str, chunk_words: int = 60, overlap: int = 10) -> list[str]:
    """Split text into sentence-aware overlapping chunks.

    Pack whole sentences up to the word budget; overlap carries trailing
    whole sentences (<= overlap words) into the next chunk. A sentence is
    never split across chunks, so an answer sentence stays intact -- the
    fixed-word chunker split q11's answer across a boundary, which no
    ranking change could recover.

    The app chunks uploaded PDFs at 500 words. The sample document is
    short, so the eval defaults to smaller chunks -- otherwise the
    whole document would be one or two chunks and recall@3 would be
    meaningless. Pass --chunk-words 500 to match production chunking
    on a longer document.
    """
    if chunk_words <= overlap:
        raise ValueError("chunk_words must be larger than overlap")
    sentences = split_sentences(text)
    chunks, current, count = [], [], 0
    for sent in sentences:
        n = len(sent.split())
        if current and count + n > chunk_words:
            chunks.append(" ".join(current))
            carry, carry_words = [], 0
            for prev in reversed(current):
                w = len(prev.split())
                if carry_words + w > overlap:
                    break
                carry.insert(0, prev)
                carry_words += w
            current, count = carry, carry_words
        current.append(sent)
        count += n
    if current:
        chunks.append(" ".join(current))
    return chunks


class TfidfRetriever:
    """A tiny TF-IDF retriever, stdlib only. Used as the baseline."""

    name = "tfidf"

    def __init__(self, chunks: list[str]) -> None:
        self.chunks = chunks
        self.doc_tokens = [tokenize(c) for c in chunks]
        doc_freq: Counter[str] = Counter()
        for tokens in self.doc_tokens:
            doc_freq.update(set(tokens))
        n = len(chunks)
        self.idf = {
            term: math.log((n + 1) / (count + 1)) + 1.0
            for term, count in doc_freq.items()
        }
        self.doc_vectors = [self._vectorise(tokens) for tokens in self.doc_tokens]

    def _vectorise(self, tokens: list[str]) -> dict[str, float]:
        counts = Counter(tokens)
        vector = {
            term: (1.0 + math.log(count)) * self.idf.get(term, 1.0)
            for term, count in counts.items()
        }
        norm = math.sqrt(sum(v * v for v in vector.values())) or 1.0
        return {term: v / norm for term, v in vector.items()}

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        query_vector = self._vectorise(tokenize(query))
        scored = []
        for idx, doc_vector in enumerate(self.doc_vectors):
            score = sum(
                weight * doc_vector.get(term, 0.0)
                for term, weight in query_vector.items()
            )
            scored.append((idx, score))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:k]


class FaissRetriever:
    """The real pipeline: Sentence-BERT embeddings + FAISS, from src/."""

    name = "faiss"

    def __init__(self, chunks: list[str]) -> None:
        from src.embedder import embed_chunks, embed_query
        from src.vector_store import VectorStore

        self.chunks = chunks
        self._embed_query = embed_query
        self.store = VectorStore()
        chunk_dicts = [{"text": c} for c in chunks]
        self.store.add(chunk_dicts, embed_chunks(chunk_dicts))

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        results = self.store.search(self._embed_query(query), top_k=k)
        ranked: list[tuple[int, float]] = []
        for item in results:
            # src/vector_store.py has changed shape before, so accept
            # (chunk, score), {"chunk": ..., "score": ...}, or a string.
            if isinstance(item, dict):
                chunk = item.get("chunk") or item.get("text") or ""
                if isinstance(chunk, dict):
                    chunk = chunk.get("text", "")
                score = float(item.get("score", 0.0))
            elif isinstance(item, (list, tuple)) and len(item) >= 2:
                chunk, score = str(item[0]), float(item[1])
            else:
                chunk, score = str(item), 0.0
            if chunk in self.chunks:
                ranked.append((self.chunks.index(chunk), score))
        return ranked[:k]


def build_retriever(backend: str, chunks: list[str]):
    if backend == "tfidf":
        return TfidfRetriever(chunks)
    if backend == "hybrid":
        from src.hybrid_search import HybridRetriever

        try:
            dense = FaissRetriever(chunks)
            dense_name = "faiss"
        except Exception as exc:
            print(
                f"FAISS unavailable for hybrid ({exc}); "
                "fusing BM25 with TF-IDF instead.",
                file=sys.stderr,
            )
            dense = TfidfRetriever(chunks)
            dense_name = "tfidf"
        retriever = HybridRetriever(chunks, dense.search)
        retriever.name = f"hybrid-bm25-{dense_name}"
        return retriever
    try:
        return FaissRetriever(chunks)
    except Exception as exc:  # missing deps, model download, etc.
        if backend == "faiss":
            raise
        print(f"FAISS backend unavailable ({exc}); falling back to TF-IDF.", file=sys.stderr)
        return TfidfRetriever(chunks)


def load_questions(path: Path) -> list[dict]:
    questions = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            questions.append(json.loads(line))
    return questions


def maybe_generate(question: str, context_chunks: list[str]) -> str | None:
    """Generate an answer with src/generator.py, if it is available."""
    try:
        import src.generator as generator
    except Exception as exc:
        print(f"Generation unavailable ({exc}); skipping --generate.", file=sys.stderr)
        return None
    for name in ("generate_answer", "generate", "answer_question"):
        fn = getattr(generator, name, None)
        if callable(fn):
            try:
                return str(fn(question, context_chunks))
            except TypeError:
                return str(fn(question, "\n\n".join(context_chunks)))
    print("No known generate function in src/generator.py; skipping.", file=sys.stderr)
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, default=3, help="chunks to retrieve")
    parser.add_argument("--chunk-words", type=int, default=60)
    parser.add_argument("--overlap", type=int, default=10)
    parser.add_argument(
        "--backend", choices=("auto", "tfidf", "faiss", "hybrid"), default="auto"
    )
    parser.add_argument(
        "--rerank",
        action="store_true",
        help="rerank a larger candidate pool down to k (cross-encoder if "
        "sentence-transformers is installed, lexical fallback otherwise)",
    )
    parser.add_argument(
        "--pool", type=int, default=10, help="candidate pool size for --rerank"
    )
    parser.add_argument(
        "--generate",
        action="store_true",
        help="also generate answers (needs GROQ_API_KEY) and score them",
    )
    parser.add_argument(
        "--price-per-1k-tokens",
        type=float,
        default=0.0,
        help="your provider price, used only to estimate generation cost",
    )
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    questions = load_questions(EVAL_DIR / "questions.jsonl")
    document = (EVAL_DIR / "sample_document.txt").read_text(encoding="utf-8")
    chunks = chunk_document(document, args.chunk_words, args.overlap)
    retriever = build_retriever(args.backend, chunks)

    per_question = []
    latencies_ms: list[float] = []
    keyword_scores: list[float] = []
    estimated_tokens = 0

    for item in questions:
        start = time.perf_counter()
        if args.rerank:
            from src.reranker import rerank

            pool = retriever.search(item["question"], k=max(args.pool, args.k))
            ranked, rerank_method = rerank(item["question"], pool, chunks, k=args.k)
        else:
            ranked = retriever.search(item["question"], k=args.k)
            rerank_method = None
        latency_ms = (time.perf_counter() - start) * 1000
        latencies_ms.append(latency_ms)

        retrieved = [chunks[idx] for idx, _ in ranked]
        relevant_rank = None
        phrase = item["relevant_phrase"].lower()
        for rank, chunk in enumerate(retrieved, start=1):
            if phrase in chunk.lower():
                relevant_rank = rank
                break

        row = {
            "id": item["id"],
            "question": item["question"],
            "relevant_rank": relevant_rank,
            "hit_at_k": relevant_rank is not None,
            "latency_ms": round(latency_ms, 3),
            "retrieved_chunk_ids": [idx for idx, _ in ranked],
        }

        if args.generate:
            answer = maybe_generate(item["question"], retrieved)
            if answer is not None:
                keywords = [kw.lower() for kw in item["expected_keywords"]]
                found = [kw for kw in keywords if kw in answer.lower()]
                coverage = len(found) / len(keywords) if keywords else 0.0
                keyword_scores.append(coverage)
                # Rough token estimate: ~1.33 tokens per word. This is
                # for relative cost comparison, not a billing number.
                words = len(answer.split()) + sum(
                    len(c.split()) for c in retrieved
                )
                estimated_tokens += int(words * 1.33)
                row["answer"] = answer
                row["answer_keyword_coverage"] = round(coverage, 3)

        per_question.append(row)

    hits = sum(1 for row in per_question if row["hit_at_k"])
    recall_at_k = hits / len(questions) if questions else 0.0
    mrr = (
        sum(
            1.0 / row["relevant_rank"]
            for row in per_question
            if row["relevant_rank"]
        )
        / len(questions)
        if questions
        else 0.0
    )

    summary = {
        "backend": retriever.name + ("+rerank" if args.rerank else ""),
        "rerank_method": rerank_method if args.rerank else None,
        "questions": len(questions),
        "chunks": len(chunks),
        "chunk_words": args.chunk_words,
        "k": args.k,
        "recall_at_k": round(recall_at_k, 3),
        "mrr": round(mrr, 3),
        "mean_retrieval_latency_ms": round(statistics.mean(latencies_ms), 3),
        "p50_retrieval_latency_ms": round(statistics.median(latencies_ms), 3),
        "generation": bool(keyword_scores),
        "answer_keyword_coverage": (
            round(statistics.mean(keyword_scores), 3) if keyword_scores else None
        ),
        "estimated_generation_tokens": estimated_tokens or None,
        "estimated_generation_cost_usd": (
            round(estimated_tokens / 1000 * args.price_per_1k_tokens, 6)
            if estimated_tokens
            else None
        ),
    }

    print(json.dumps(summary, indent=2))
    misses = [row["id"] for row in per_question if not row["hit_at_k"]]
    if misses:
        print(f"Misses at k={args.k}: {', '.join(misses)}")

    if args.output:
        args.output.write_text(
            json.dumps(
                {"summary": summary, "per_question": per_question}, indent=2
            ),
            encoding="utf-8",
        )
        print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
