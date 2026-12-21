"""Hexagonal ports. Adapters live in ``gkg.adapters`` / ``gkg.llm`` / ``gkg.extraction``;
``gkg.container`` wires them."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Protocol

from gkg.domain import (
    Chunk,
    CommunitySummary,
    Draft,
    Edge,
    ExtractionResult,
    GraphPath,
    Node,
    QueryPlan,
    Usage,
)
from gkg.query.lexicon import Lexicon


class GraphStore(Protocol):
    """Property-graph storage. Merging logic lives in the domain/ingest layer; adapters only
    persist and fetch, so in-memory and Neo4j behave identically."""

    def get_node(self, node_id: str) -> Node | None: ...
    def put_node(self, node: Node) -> None: ...
    def get_edge(self, source: str, relation: str, target: str) -> Edge | None: ...
    def put_edge(self, edge: Edge) -> None: ...
    def delete_node(self, node_id: str) -> None:
        """Delete a node and all its edges."""
        ...
    def delete_edge(self, source: str, relation: str, target: str) -> None: ...
    def nodes(self) -> list[Node]: ...
    def edges(self) -> list[Edge]: ...
    def edges_of(self, node_id: str, direction: str, relations: Iterable[str] | None = None) -> list[Edge]: ...
    def remove_provenance(self, doc_id: str) -> tuple[int, int]:
        """Drop provenance from ``doc_id``; delete nodes/edges left without any. Returns
        (nodes_deleted, edges_deleted)."""
        ...
    def clear(self) -> None: ...
    def close(self) -> None: ...


class ChunkStore(Protocol):
    def put(self, chunks: list[Chunk]) -> None: ...
    def get(self, chunk_id: str) -> Chunk | None: ...
    def delete_doc(self, doc_id: str) -> None: ...
    def all(self) -> list[Chunk]: ...


class Embedder(Protocol):
    dim: int

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class VectorIndex(Protocol):
    def upsert(self, chunks: list[Chunk]) -> None: ...
    def delete_doc(self, doc_id: str) -> None: ...
    def search(self, query: str, k: int) -> list[tuple[Chunk, float]]: ...


class Extractor(Protocol):
    name: str

    def extract(self, chunk: Chunk) -> tuple[ExtractionResult, Usage]: ...


class ReasoningLLM(Protocol):
    """Everything on the query side that needs a language model."""

    name: str

    def plan(self, question: str) -> tuple[QueryPlan, Usage]: ...

    def answer_from_chunks(
        self, question: str, plan: QueryPlan, chunks: list[Chunk], lexicon: Lexicon
    ) -> tuple[Draft, Usage]: ...

    def answer_from_paths(
        self, question: str, plan: QueryPlan, paths: list[GraphPath], answers: list[Node]
    ) -> tuple[Draft, Usage]: ...

    def summarize_community(
        self, community_id: int, nodes: list[Node], edges: list[Edge]
    ) -> tuple[CommunitySummary, Usage]: ...

    def answer_global(
        self, question: str, plan: QueryPlan, summaries: list[CommunitySummary], lexicon: Lexicon
    ) -> tuple[Draft, Usage]: ...
