from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import pytest

from gkg.adapters.memory_graph import NetworkXGraphStore
from gkg.config import Settings
from gkg.container import Container, build_container
from gkg.observability import quiet_logging

ROOT = Path(__file__).resolve().parents[1]
quiet_logging()


def make_settings(**overrides: object) -> Settings:
    base: dict[str, object] = {"env": "test", "llm_provider": "fake", "extractor": "fixture",
                               "graph_backend": "memory", "embedding_provider": "hashing",
                               "reranker": "none", "load_corpus_on_startup": False}
    base.update(overrides)
    return Settings(**base)  # type: ignore[arg-type]


@pytest.fixture(autouse=True)
def _no_real_anthropic_client(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests must never reach the real API: constructing a real client fails loudly."""
    import anthropic

    def _forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("tests must not construct a real Anthropic client")

    monkeypatch.setattr(anthropic, "Anthropic", _forbidden)
    monkeypatch.setattr(anthropic, "AsyncAnthropic", _forbidden)


@pytest.fixture(scope="session")
def loaded() -> Container:
    """The bundled corpus, ingested once with fixture extraction (read-only use in tests)."""
    c = build_container(make_settings(), graph=NetworkXGraphStore())
    c.load_bundled_corpus()
    return c


@pytest.fixture
def fresh() -> Iterator[Container]:
    c = build_container(make_settings(), graph=NetworkXGraphStore())
    yield c
    c.close()


def neo4j_params() -> dict[str, str] | None:
    uri = os.environ.get("GKG_TEST_NEO4J_URI")
    if not uri:
        if os.environ.get("GKG_REQUIRE_NEO4J") == "1":
            pytest.fail("GKG_REQUIRE_NEO4J=1 but GKG_TEST_NEO4J_URI is not set")
        return None
    return {"uri": uri, "user": os.environ.get("GKG_TEST_NEO4J_USER", "neo4j"),
            "password": os.environ.get("GKG_TEST_NEO4J_PASSWORD", "")}
