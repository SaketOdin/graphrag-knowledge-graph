"""Composition root: the only place that decides which adapter implements which port."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from gkg.adapters.memory_graph import NetworkXGraphStore
from gkg.adapters.vector import HashingEmbedder, HybridVectorIndex, MemoryChunkStore
from gkg.config import Settings
from gkg.domain import Usage
from gkg.extraction.fixture import FixtureExtractor, RuleBasedExtractor
from gkg.ingest.pipeline import IngestionService
from gkg.ports import Embedder, Extractor, GraphStore, ReasoningLLM, Reranker
from gkg.query.communities import CommunityIndex
from gkg.query.engine import QueryEngine
from gkg.text import load_corpus

ROOT = Path(__file__).resolve().parents[1]


def resolve_path(p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() or path.exists() else ROOT / path


def load_scripted_plans(path: Path) -> dict[str, dict[str, Any]]:
    plans: dict[str, dict[str, Any]] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if "scripted_plan" in row:
                    plans[row["question"]] = row["scripted_plan"]
    return plans


@dataclass
class Container:
    settings: Settings
    graph: GraphStore
    chunks: MemoryChunkStore
    index: HybridVectorIndex
    extractor: Extractor
    llm: ReasoningLLM
    ingestion: IngestionService
    communities: CommunityIndex
    engine: QueryEngine

    def load_bundled_corpus(self) -> dict[str, object]:
        docs = load_corpus(resolve_path(self.settings.corpus_dir))
        return self.ingestion.ingest(docs).as_dict()

    def load_corpus_if_empty(self) -> None:
        """A graph that already has documents is left alone, so deleted samples stay deleted."""
        if not self.graph.documents():
            self.load_bundled_corpus()

    def cost_usd(self, usage: Usage) -> float:
        s = self.settings
        return round((usage.input_tokens * s.price_input_per_mtok + usage.output_tokens * s.price_output_per_mtok
                      + usage.cache_read_tokens * s.price_cache_read_per_mtok) / 1_000_000, 6)

    def close(self) -> None:
        self.graph.close()


def build_graph_store(settings: Settings) -> GraphStore:
    if settings.graph_backend == "neo4j":
        from gkg.adapters.neo4j_graph import Neo4jGraphStore

        store = Neo4jGraphStore(settings.neo4j_uri, settings.neo4j_user,
                                settings.neo4j_password.get_secret_value(), settings.neo4j_database)
        store.start()
        return store
    return NetworkXGraphStore()


def build_container(settings: Settings, *, llm: ReasoningLLM | None = None,
                    extractor: Extractor | None = None, graph: GraphStore | None = None) -> Container:
    graph = graph or build_graph_store(settings)
    chunks = MemoryChunkStore()
    embedder: Embedder = HashingEmbedder(settings.embedding_dim)
    reranker: Reranker | None = None
    if settings.embedding_provider == "fastembed":
        from gkg.adapters.local_models import FastEmbedder

        embedder = FastEmbedder(settings.embedding_model)
    if settings.reranker == "local":
        from gkg.adapters.local_models import LocalReranker

        reranker = LocalReranker(settings.rerank_model)
    index = HybridVectorIndex(embedder, reranker=reranker, candidates=settings.rerank_candidates)

    claude = None
    if settings.llm_provider == "claude" or settings.extractor == "claude":
        from gkg.llm.claude import ClaudeClient

        claude = ClaudeClient(settings.claude_model, settings.claude_effort, settings.claude_max_tokens,
                              settings.claude_fallbacks)
    if extractor is None:
        if settings.extractor == "claude":
            from gkg.llm.claude import ClaudeExtractor

            assert claude is not None
            extractor = ClaudeExtractor(claude)
        elif settings.extractor == "rules":
            extractor = RuleBasedExtractor()
        else:
            extractor = FixtureExtractor.from_file(resolve_path(settings.annotations_path), RuleBasedExtractor())
    if llm is None:
        if settings.llm_provider == "claude":
            from gkg.llm.claude import ClaudeLLM

            assert claude is not None
            llm = ClaudeLLM(claude)
        else:
            from gkg.llm.fake import ScriptedLLM

            llm = ScriptedLLM(load_scripted_plans(resolve_path(settings.questions_path)))

    ingestion = IngestionService(graph, chunks, index, extractor, chunk_words=settings.chunk_words,
                                 workers=settings.extraction_workers,
                                 max_chunks=settings.max_chunks_per_document)
    communities = CommunityIndex(graph, llm, seed=settings.community_seed)
    engine = QueryEngine(graph, index, chunks, llm, communities, ingestion.refresh, settings.top_k)
    return Container(settings, graph, chunks, index, extractor, llm, ingestion, communities, engine)
