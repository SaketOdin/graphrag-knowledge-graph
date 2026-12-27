"""Small models that run on your own CPU through ``fastembed`` (the ``embeddings`` extra).
They are downloaded once, on first use. No API key, and no text leaves the machine."""

from __future__ import annotations

import threading
from typing import Any


class _Lazy:
    def __init__(self, name: str) -> None:
        self.name = name
        self._model: Any = None
        self._lock = threading.Lock()

    def _build(self) -> Any:
        raise NotImplementedError

    def model(self) -> Any:
        with self._lock:
            if self._model is None:
                try:
                    self._model = self._build()
                except ImportError as exc:
                    raise RuntimeError(
                        "fastembed is not installed: pip install '.[embeddings]', or set "
                        "GKG_EMBEDDING_PROVIDER=hashing and GKG_RERANKER=none") from exc
                except ValueError as exc:  # a failed download is not the document's fault
                    raise RuntimeError(f"the model {self.name} could not be loaded: {exc}") from exc
        return self._model


class FastEmbedder(_Lazy):
    def _build(self) -> Any:
        from fastembed import TextEmbedding

        return TextEmbedding(model_name=self.name)

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in self.model().embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self.model().query_embed(text))).tolist()


class LocalReranker(_Lazy):
    def _build(self) -> Any:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        return TextCrossEncoder(model_name=self.name)

    def score(self, query: str, texts: list[str]) -> list[float]:
        return [float(s) for s in self.model().rerank(query, texts)]
