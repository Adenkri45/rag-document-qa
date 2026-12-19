"""Hybrid retrieval: BM25 keyword search fused with dense search.

Dense embeddings are good at meaning ("cancel my plan" ~ "end your
subscription") but can miss exact terms like error codes, product
names, or numbers. BM25 is the opposite. Running both and fusing the
rankings with Reciprocal Rank Fusion (RRF) is a cheap, robust way to
get the strengths of each without tuning score scales against each
other -- RRF only uses ranks, so the two score ranges never need to
be normalised.

BM25 is implemented here with the standard library only, so the eval
harness can run it in CI with no extra dependency.
"""

from __future__ import annotations

import math
import re
from collections import Counter

TOKEN_RE = re.compile(r"[a-z0-9$%.]+")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


class BM25:
    """Okapi BM25 over a fixed list of chunk texts."""

    def __init__(self, chunks: list[str], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.doc_tokens = [tokenize(c) for c in chunks]
        self.doc_freqs = [Counter(t) for t in self.doc_tokens]
        self.doc_lengths = [len(t) for t in self.doc_tokens]
        self.avg_length = (
            sum(self.doc_lengths) / len(self.doc_lengths) if self.doc_lengths else 0.0
        )
        doc_freq: Counter[str] = Counter()
        for tokens in self.doc_tokens:
            doc_freq.update(set(tokens))
        n = len(chunks)
        # Robertson/Spärck Jones idf, floored at a small positive value
        # so very common terms still contribute a little.
        self.idf = {
            term: max(math.log(1 + (n - count + 0.5) / (count + 0.5)), 0.01)
            for term, count in doc_freq.items()
        }

    def search(self, query: str, k: int = 3) -> list[tuple[int, float]]:
        query_terms = tokenize(query)
        scored = []
        for idx, freqs in enumerate(self.doc_freqs):
            length = self.doc_lengths[idx] or 1
            score = 0.0
            for term in query_terms:
                tf = freqs.get(term, 0)
                if not tf:
                    continue
                denom = tf + self.k1 * (1 - self.b + self.b * length / (self.avg_length or 1))
                score += self.idf.get(term, 0.0) * (tf * (self.k1 + 1)) / denom
            scored.append((idx, score))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:k]


def reciprocal_rank_fusion(
    rankings: list[list[tuple[int, float]]], k: int = 3, rrf_k: int = 60
) -> list[tuple[int, float]]:
    """Fuse ranked lists by rank only: score = sum(1 / (rrf_k + rank))."""
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, (idx, _score) in enumerate(ranking, start=1):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (rrf_k + rank)
    ordered = sorted(fused.items(), key=lambda item: item[1], reverse=True)
    return ordered[:k]


class HybridRetriever:
    """Fuse a keyword ranking with a dense ranking via RRF.

    `dense_search(query, k)` is any callable returning
    [(chunk_index, score), ...] -- FAISS in production, TF-IDF in the
    eval fallback. Each side over-fetches `fetch_k` candidates so a
    chunk ranked just outside the top-k on one side can still win on
    the combined ranking.
    """

    name = "hybrid"

    def __init__(self, chunks: list[str], dense_search, fetch_k: int = 10):
        self.chunks = chunks
        self.bm25 = BM25(chunks)
        self.dense_search = dense_search
        self.fetch_k = fetch_k

    def search(self, query: str, k: int = 3) -> list[tuple[int, float]]:
        fetch = max(self.fetch_k, k)
        keyword_ranking = self.bm25.search(query, k=fetch)
        dense_ranking = self.dense_search(query, fetch)
        return reciprocal_rank_fusion([keyword_ranking, dense_ranking], k=k)
