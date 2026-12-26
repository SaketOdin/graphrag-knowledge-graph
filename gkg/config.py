"""Typed configuration from ``GKG_``-prefixed environment variables."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

Effort = Literal["low", "medium", "high", "xhigh", "max"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="GKG_", extra="ignore")

    env: Literal["dev", "test", "prod"] = "dev"

    # LLM: "fake" = scripted, offline, deterministic (CI default)
    llm_provider: Literal["claude", "fake"] = "fake"
    extractor: Literal["claude", "fixture", "rules"] = "fixture"
    claude_model: str = "claude-opus-5-5"
    claude_effort: Effort = "medium"
    claude_max_tokens: int = 16000
    claude_fallbacks: bool = True

    # Graph store
    graph_backend: Literal["memory", "neo4j"] = "memory"
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: SecretStr = SecretStr("")
    neo4j_database: str = "neo4j"

    # Data
    corpus_dir: str = "data/corpus"
    annotations_path: str = "data/annotations.txt"
    questions_path: str = "evals/questions.jsonl"
    chunk_words: int = 120
    top_k: int = 4
    # "hashing" needs no download but only matches shared words; "fastembed" is a local model
    # (the `embeddings` extra). The local reranker reads the best passages again, also on the CPU.
    embedding_provider: Literal["hashing", "fastembed"] = "hashing"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 512  # hashing only
    reranker: Literal["none", "local"] = "none"
    rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    rerank_candidates: int = 20
    extraction_workers: int = Field(default=4, ge=1)  # model calls at the same time per document
    max_upload_mb: int = 25
    max_chunks_per_document: int = 500  # one extraction call each
    community_seed: int = 42

    # API
    api_key: SecretStr = SecretStr("")  # empty = auth disabled (dev only)
    load_corpus_on_startup: bool = True  # only into an empty graph

    # Cost model (USD per million tokens) used to price usage in eval reports. Defaults are
    # assumptions for illustration; set them to your contract prices.
    price_input_per_mtok: float = 5.0
    price_output_per_mtok: float = 25.0
    price_cache_read_per_mtok: float = 0.5


@lru_cache
def get_settings() -> Settings:
    return Settings()
