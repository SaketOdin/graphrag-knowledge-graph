"""One behavioural contract, run against every GraphStore adapter.

The in-memory adapter always runs. The Neo4j adapter runs when GKG_TEST_NEO4J_URI is set (CI
service container, dev container); with GKG_REQUIRE_NEO4J=1 a missing Neo4j fails instead of skipping.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from gkg.adapters.memory_graph import NetworkXGraphStore
from gkg.domain import Edge, Node
from gkg.ports import GraphStore
from tests.conftest import neo4j_params


def _stores() -> list[object]:
    return ["memory", pytest.param("neo4j", marks=pytest.mark.neo4j)]


@pytest.fixture(params=_stores())
def store(request: pytest.FixtureRequest) -> Iterator[GraphStore]:
    if request.param == "memory":
        yield NetworkXGraphStore()
        return
    params = neo4j_params()
    if params is None:
        pytest.skip("GKG_TEST_NEO4J_URI not set")
    from gkg.adapters.neo4j_graph import Neo4jGraphStore

    s = Neo4jGraphStore(params["uri"], params["user"], params["password"])
    s.start()
    s.clear()
    yield s
    s.clear()
    s.close()


def _seed(s: GraphStore) -> None:
    s.put_node(Node(id="pay", name="Halcyon Pay", type="Product", aliases=["HPay"], chunk_ids=["d1#0", "d2#0"]))
    s.put_node(Node(id="ledger", name="LedgerCore", type="Product", chunk_ids=["d1#0"]))
    s.put_node(Node(id="team", name="Payments Team", type="Organization", chunk_ids=["d2#0"]))
    s.put_edge(Edge.asserted("pay", "DEPENDS_ON", "ledger", "d1#0", "Halcyon Pay depends on LedgerCore"))
    e = Edge.asserted("team", "OWNS", "ledger", "d1#0", "owned LedgerCore", "2022-01", "2025-04")
    s.put_edge(e)
    s.put_edge(Edge.asserted("team", "OWNS", "pay", "d2#0", "owns Halcyon Pay"))


def test_nodes_round_trip(store: GraphStore) -> None:
    _seed(store)
    n = store.get_node("pay")
    assert n is not None and n.aliases == ["HPay"] and n.chunk_ids == ["d1#0", "d2#0"]
    assert {x.id for x in store.nodes()} == {"pay", "ledger", "team"}
    assert store.get_node("missing") is None


def test_edges_round_trip_with_interval(store: GraphStore) -> None:
    _seed(store)
    e = store.get_edge("team", "OWNS", "ledger")
    assert e is not None and e.valid_from == "2022-01" and e.valid_to == "2025-04"
    assert e.evidence == ["owned LedgerCore"]
    assert len(store.edges()) == 3


def test_edges_of_filters_direction_and_type(store: GraphStore) -> None:
    _seed(store)
    assert {e.source for e in store.edges_of("ledger", "in")} == {"pay", "team"}
    assert [e.source for e in store.edges_of("ledger", "in", ["OWNS"])] == ["team"]
    assert {e.target for e in store.edges_of("team", "out", ["OWNS"])} == {"ledger", "pay"}
    assert store.edges_of("ledger", "out") == []


def test_put_edge_requires_endpoints(store: GraphStore) -> None:
    with pytest.raises(KeyError):
        store.put_edge(Edge.asserted("nope", "OWNS", "nada", "d#0"))


def test_remove_provenance_prunes_orphans(store: GraphStore) -> None:
    _seed(store)
    store.remove_provenance("d1")
    assert store.get_node("ledger") is None  # only d1 mentioned it
    pay = store.get_node("pay")
    assert pay is not None and pay.chunk_ids == ["d2#0"]
    assert store.get_edge("pay", "DEPENDS_ON", "ledger") is None
    assert store.get_edge("team", "OWNS", "pay") is not None


def test_delete_node_and_edge(store: GraphStore) -> None:
    _seed(store)
    store.delete_edge("team", "OWNS", "pay")
    assert store.get_edge("team", "OWNS", "pay") is None
    store.delete_node("ledger")
    assert store.get_node("ledger") is None
    assert store.edges_of("team", "out") == []


def test_rejects_non_schema_relation_or_label() -> None:
    from gkg.adapters.neo4j_graph import _label, _rel

    with pytest.raises(ValueError):
        _rel("OWNS]->(x) DETACH DELETE x //")
    with pytest.raises(ValueError):
        _label("Person:Admin")
