"""Vector side: a deterministic hashing embedder, an in-memory hybrid (dense + BM25, fused with
RRF) chunk index, and an in-memory chunk store.

This is deliberately the same retrieval recipe as the sibling repos (``enterprise-rag-platform``,
``agentic-rag-assistant``), so the vector-only baseline is a fair, non-strawman comparison.
"""

from __future__ import annotations

import hashlib
import math
import threading
from collections import Counter

import structlog

from gkg.domain import Chunk
from gkg.observability import RERANK_FAILURES
from gkg.ports import Embedder, Reranker
from gkg.text import content_tokens

log = structlog.get_logger(__name__)


def _normalize(vec: list[float]) -> list[float]:
    n = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / n for v in vec]


class HashingEmbedder:
    """Unigram + bigram signed feature hashing, L2-normalised. No model download."""

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim
        self.name = f"hashing-{dim}"

    def _one(self, text: str) -> list[float]:
        toks = content_tokens(text)
        feats = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:], strict=False)]
        vec = [0.0] * self.dim
        for f in feats:
            h = int.from_bytes(hashlib.blake2b(f.encode(), digest_size=8).digest(), "big")
            vec[h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        return _normalize(vec)

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._one(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._one(text)


class MemoryChunkStore:
    def __init__(self) -> None:
        self._chunks: dict[str, Chunk] = {}

    def put(self, chunks: list[Chunk]) -> None:
        self._chunks = self._chunks | {c.id: c for c in chunks}

    def replace_all(self, chunks: list[Chunk]) -> None:
        self._chunks = {c.id: c for c in chunks}

    def get(self, chunk_id: str) -> Chunk | None:
        return self._chunks.get(chunk_id)

    def delete_doc(self, doc_id: str) -> None:
        self._chunks = {k: c for k, c in self._chunks.items() if c.doc_id != doc_id}

    def all(self) -> list[Chunk]:
        return list(self._chunks.values())


class HybridVectorIndex:
    """Kept in memory for speed; the vectors are also stored with the graph, so it can be
    filled again without computing them."""

    def __init__(self, embedder: Embedder, rrf_k: int = 60, k1: float = 1.2, b: float = 0.75,
                 reranker: Reranker | None = None, candidates: int = 20) -> None:
        self._emb = embedder
        self.embedder_name = embedder.name
        self._reranker, self._candidates = reranker, candidates
        self._rrf_k = rrf_k
        self._k1, self._b = k1, b
        self._chunks: dict[str, Chunk] = {}
        self._vecs: dict[str, list[float]] = {}
        self._tf: dict[str, Counter[str]] = {}
        self._lock = threading.Lock()

    def embed(self, chunks: list[Chunk]) -> list[list[float]]:
        return self._emb.embed([f"{c.title}\n{c.text}" for c in chunks])

    def replace_all(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        with self._lock:
            self._chunks, self._vecs, self._tf = {}, {}, {}
            self._put(chunks, vectors)

    def put(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        with self._lock:
            self._put(chunks, vectors)

    def _put(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        for c, v in zip(chunks, vectors, strict=True):
            self._chunks[c.id] = c
            self._vecs[c.id] = v
            self._tf[c.id] = Counter(content_tokens(f"{c.title} {c.text}"))

    def delete_doc(self, doc_id: str) -> None:
        with self._lock:
            for cid in [c for c, ch in self._chunks.items() if ch.doc_id == doc_id]:
                del self._chunks[cid], self._vecs[cid], self._tf[cid]

    def _bm25(self, query: str) -> dict[str, float]:
        q = content_tokens(query)
        n = len(self._tf) or 1
        avg = sum(sum(tf.values()) for tf in self._tf.values()) / n
        scores: dict[str, float] = {}
        for term in set(q):
            df = sum(1 for tf in self._tf.values() if term in tf)
            if not df:
                continue
            idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
            for cid, tf in self._tf.items():
                f = tf.get(term, 0)
                if f:
                    dl = sum(tf.values())
                    scores[cid] = scores.get(cid, 0.0) + idf * f * (self._k1 + 1) / (
                        f + self._k1 * (1 - self._b + self._b * dl / avg))
        return scores

    def search(self, query: str, k: int) -> list[tuple[Chunk, float]]:
        if not self._chunks:
            return []
        qv = self._emb.embed_query(query)
        with self._lock:
            hits = self._fused(query, qv, max(k, self._candidates) if self._reranker else k)
        return self._rerank(query, hits)[:k]

    def _rerank(self, query: str, hits: list[tuple[Chunk, float]]) -> list[tuple[Chunk, float]]:
        if self._reranker is None or len(hits) < 2:
            return hits
        try:
            scores = self._reranker.score(query, [f"{c.title}\n{c.text}" for c, _ in hits])
        except Exception as exc:  # the search order is still a good answer
            RERANK_FAILURES.inc()
            log.warning("rerank_failed", error=repr(exc))
            return hits
        order = sorted(range(len(hits)), key=lambda i: scores[i], reverse=True)
        return [(hits[i][0], round(1.0 / rank, 6)) for rank, i in enumerate(order, start=1)]

    def _fused(self, query: str, qv: list[float], k: int) -> list[tuple[Chunk, float]]:
        dense = {cid: sum(a * b for a, b in zip(qv, v, strict=True)) for cid, v in self._vecs.items()}
        sparse = self._bm25(query)
        fused: dict[str, float] = {}
        for ranking in (dense, sparse):
            for rank, cid in enumerate(sorted(ranking, key=lambda c: (-ranking[c], c))):
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (self._rrf_k + rank + 1)
        best = sorted(fused, key=lambda c: (-fused[c], c))[:k]
        return [(self._chunks[c], round(fused[c], 6)) for c in best]
