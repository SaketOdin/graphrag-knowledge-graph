"""End-to-end against a real Neo4j: ingest the corpus, answer graph questions, update incrementally.

Runs in CI (``neo4j:5`` service container) and in the dev container. Skipped elsewhere unless
GKG_TEST_NEO4J_URI is set; GKG_REQUIRE_NEO4J=1 turns the skip into a failure.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from gkg.container import Container, build_container
from gkg.text import load_corpus
from tests.conftest import ROOT, make_settings, neo4j_params

pytestmark = pytest.mark.neo4j


@pytest.fixture(scope="module")
def neo() -> Iterator[Container]:
    params = neo4j_params()
    if params is None:
        pytest.skip("GKG_TEST_NEO4J_URI not set")
    from gkg.adapters.neo4j_graph import Neo4jGraphStore

    store = Neo4jGraphStore(params["uri"], params["user"], params["password"])
    store.start()
    store.clear()
    c = build_container(make_settings(graph_backend="neo4j"), graph=store)
    c.load_bundled_corpus()
    yield c
    store.clear()
    c.close()


def test_graph_matches_in_memory_build(neo: Container, loaded: Container) -> None:
    assert {n.id for n in neo.graph.nodes()} == {n.id for n in loaded.graph.nodes()}
    assert {e.key for e in neo.graph.edges()} == {e.key for e in loaded.graph.edges()}


@pytest.mark.parametrize(("question", "expected"), [
    ("Which teams depend on LedgerCore, directly or indirectly?",
     {"payments-team", "fraud-analytics-team", "mobile-team"}),
    ("Who led Project Atlas before Marcus Bell?", {"priya-raman"}),
    ("What is the current version of the Data Retention Policy?", {"data-retention-policy-v3"}),
])
def test_questions_over_neo4j(neo: Container, question: str, expected: set[str]) -> None:
    assert set(neo.engine.ask(question, "graph").entity_ids) == expected


def test_incremental_delete_on_neo4j(neo: Container) -> None:
    docs = {d.id: d for d in load_corpus(ROOT / "data" / "corpus")}
    assert neo.ingestion.delete("evt-002-signalpost-outage")
    assert neo.graph.get_node("signalpost-sms-outage") is None
    neo.ingestion.ingest([docs["evt-002-signalpost-outage"]])
    assert neo.graph.get_edge("signalpost-sms-outage", "AFFECTED", "notify") is not None
