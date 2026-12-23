"""Rerank retrieved candidates before generation.

First-stage retrieval (dense / BM25 / hybrid) is fast but scores the
query and each chunk separately. A reranker looks at the query and a
candidate together, which is slower per pair but more accurate, so it
only runs on a small candidate pool (e.g. top 10 -> top 3).

If sentence-transformers is installed, a cross-encoder
(cross-encoder/ms-marco-MiniLM-L-6-v2) does the scoring. Otherwise a
small lexical fallback runs: query-term coverage plus a bonus for
matching word pairs, so the eval and CI work with no model download.
The fallback is weaker than a cross-encoder and is named as such in
eval output -- it exists to keep the pipeline shape testable.
"""

from __future__ import annotations

import re
from collections import Counter

TOKEN_RE = re.compile(r"[a-z0-9$%.]+")
STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "what", "when",
    "where", "which", "who", "how", "do", "does", "did", "can",
    "could", "i", "you", "we", "it", "in", "on", "of", "to", "for",
    "and", "or", "if", "my", "your", "me", "at", "by", "with",
}

_model = None
_model_tried = False


def _tokens(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


def _cross_encoder():
    """Load the cross-encoder once, or return None if unavailable."""
    global _model, _model_tried
    if _model_tried:
        return _model
    _model_tried = True
    try:
        from sentence_transformers import CrossEncoder

        _model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    except Exception:
        _model = None
    return _model


def _lexical_score(query: str, text: str) -> float:
    query_terms = _tokens(query)
    if not query_terms:
        return 0.0
    text_terms = _tokens(text)
    counts = Counter(text_terms)
    # Coverage of distinct query terms, lightly weighted by frequency.
    coverage = sum(1.0 + 0.1 * min(counts[t], 3) for t in set(query_terms) if counts[t])
    coverage /= len(set(query_terms))
    # Bonus when adjacent query words appear adjacent in the chunk,
    # which usually means the chunk is about the same thing.
    text_pairs = set(zip(text_terms, text_terms[1:]))
    query_pairs = list(zip(query_terms, query_terms[1:]))
    pair_bonus = (
        0.5 * sum(1 for p in query_pairs if p in text_pairs) / len(query_pairs)
        if query_pairs
        else 0.0
    )
    return coverage + pair_bonus


def rerank(
    query: str,
    candidates: list[tuple[int, float]],
    chunks: list[str],
    k: int = 3,
) -> tuple[list[tuple[int, float]], str]:
    """Reorder (chunk_id, score) candidates; return top-k and method name."""
    if not candidates:
        return [], "none"
    model = _cross_encoder()
    if model is not None:
        scores = model.predict([(query, chunks[idx]) for idx, _ in candidates])
        scored = [
            (idx, float(score))
            for (idx, _), score in zip(candidates, scores)
        ]
        method = "cross-encoder"
    else:
        # Blend in a small prior from the original retrieval rank, so
        # the weaker lexical scorer refines the ranking instead of
        # replacing a good hybrid ranking outright.
        scored = [
            (idx, _lexical_score(query, chunks[idx]) + 0.3 / (rank + 1))
            for rank, (idx, _) in enumerate(candidates)
        ]
        method = "lexical-fallback"
    # Original rank breaks ties, so equal scores keep retrieval order.
    order = {idx: rank for rank, (idx, _) in enumerate(candidates)}
    scored.sort(key=lambda item: (-item[1], order[item[0]]))
    return scored[:k], method
