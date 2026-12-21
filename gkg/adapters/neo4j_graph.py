"""Neo4j ``GraphStore`` using the official ``neo4j`` Python driver and parameterised Cypher.

Model: ``(:Entity:<Type> {id, name, type, aliases, chunk_ids})`` and relationships typed by the
schema relation (``-[:OWNS {chunk_ids, evidence, froms, tos}]->``).

Cypher cannot parameterise labels or relationship types, so those are the only values spliced
into query text, and only after checking them against the schema allowlist. Everything else is
a query parameter. No query text ever comes from a user or a model.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from gkg.domain import Edge, Node
from gkg.schema import ENTITY_TYPES, RELATION_TYPES


def _label(entity_type: str) -> str:
    if entity_type not in ENTITY_TYPES:
        raise ValueError(f"not a schema entity type: {entity_type!r}")
    return entity_type


def _rel(relation: str) -> str:
    if relation not in RELATION_TYPES:
        raise ValueError(f"not a schema relation: {relation!r}")
    return relation


def _node(props: dict[str, Any]) -> Node:
    return Node(id=props["id"], name=props["name"], type=props["type"],
                aliases=list(props.get("aliases") or []), chunk_ids=list(props.get("chunk_ids") or []))


def _edge(s: str, rel: str, t: str, props: dict[str, Any]) -> Edge:
    return Edge(source=s, relation=rel, target=t,  # type: ignore[arg-type]
                chunk_ids=list(props.get("chunk_ids") or []), evidence=list(props.get("evidence") or []),
                froms=list(props.get("froms") or []), tos=list(props.get("tos") or []))


_EDGE_RETURN = "RETURN a.id AS s, type(r) AS rel, b.id AS t, properties(r) AS r"


class Neo4jGraphStore:
    def __init__(self, uri: str, user: str, password: str, database: str = "neo4j",
                 driver: Any = None) -> None:
        if driver is None:
            from neo4j import GraphDatabase

            driver = GraphDatabase.driver(uri, auth=(user, password))
        self._driver = driver
        self._db = database

    # -- plumbing
    def _run(self, query: str, **params: Any) -> list[Any]:
        records, _, _ = self._driver.execute_query(query, params, database_=self._db)
        return list(records)

    def start(self) -> None:
        self._driver.verify_connectivity()
        self._run("CREATE CONSTRAINT entity_id IF NOT EXISTS FOR (n:Entity) REQUIRE n.id IS UNIQUE")

    def close(self) -> None:
        self._driver.close()

    # -- nodes
    def get_node(self, node_id: str) -> Node | None:
        rows = self._run("MATCH (n:Entity {id: $id}) RETURN properties(n) AS n", id=node_id)
        return _node(rows[0]["n"]) if rows else None

    def put_node(self, node: Node) -> None:
        self._run(
            "MERGE (n:Entity {id: $id}) "
            "SET n.name = $name, n.type = $type, n.aliases = $aliases, n.chunk_ids = $chunk_ids, "
            f"n:{_label(node.type)}",
            id=node.id, name=node.name, type=node.type, aliases=node.aliases, chunk_ids=node.chunk_ids,
        )

    def delete_node(self, node_id: str) -> None:
        self._run("MATCH (n:Entity {id: $id}) DETACH DELETE n", id=node_id)

    def nodes(self) -> list[Node]:
        return [_node(r["n"]) for r in self._run("MATCH (n:Entity) RETURN properties(n) AS n ORDER BY n.id")]

    # -- edges
    def get_edge(self, source: str, relation: str, target: str) -> Edge | None:
        rows = self._run(
            "MATCH (a:Entity {id: $s})-[r]->(b:Entity {id: $t}) WHERE type(r) = $rel " + _EDGE_RETURN,
            s=source, t=target, rel=_rel(relation),
        )
        return _edge(rows[0]["s"], rows[0]["rel"], rows[0]["t"], rows[0]["r"]) if rows else None

    def put_edge(self, edge: Edge) -> None:
        rows = self._run(
            "MATCH (a:Entity {id: $s}), (b:Entity {id: $t}) "
            f"MERGE (a)-[r:{_rel(edge.relation)}]->(b) "
            "SET r.chunk_ids = $chunk_ids, r.evidence = $evidence, r.froms = $froms, r.tos = $tos "
            "RETURN count(r) AS n",
            s=edge.source, t=edge.target, chunk_ids=edge.chunk_ids, evidence=edge.evidence,
            froms=edge.froms, tos=edge.tos,
        )
        if not rows or rows[0]["n"] == 0:
            raise KeyError(f"both endpoints must exist: {edge.key}")

    def delete_edge(self, source: str, relation: str, target: str) -> None:
        self._run(
            "MATCH (a:Entity {id: $s})-[r]->(b:Entity {id: $t}) WHERE type(r) = $rel DELETE r",
            s=source, t=target, rel=_rel(relation),
        )

    def edges(self) -> list[Edge]:
        rows = self._run("MATCH (a:Entity)-[r]->(b:Entity) " + _EDGE_RETURN + " ORDER BY s, rel, t")
        return [_edge(r["s"], r["rel"], r["t"], r["r"]) for r in rows]

    def edges_of(self, node_id: str, direction: str, relations: Iterable[str] | None = None) -> list[Edge]:
        rels = [_rel(r) for r in relations] if relations is not None else None
        pattern = ("MATCH (a:Entity {id: $id})-[r]->(b:Entity) " if direction == "out"
                   else "MATCH (a:Entity)-[r]->(b:Entity {id: $id}) ")
        rows = self._run(pattern + "WHERE $rels IS NULL OR type(r) IN $rels " + _EDGE_RETURN,
                         id=node_id, rels=rels)
        return [_edge(r["s"], r["rel"], r["t"], r["r"]) for r in rows]

    # -- incremental updates
    def remove_provenance(self, doc_id: str) -> tuple[int, int]:
        prefix = doc_id + "#"
        nodes_deleted = edges_deleted = 0
        rows = self._run(
            "MATCH (a:Entity)-[r]->(b:Entity) WHERE any(c IN r.chunk_ids WHERE c STARTS WITH $p) "
            + _EDGE_RETURN, p=prefix,
        )
        for r in rows:
            edge = _edge(r["s"], r["rel"], r["t"], r["r"])
            kept = edge.without_doc(doc_id)
            if kept is None:
                self.delete_edge(edge.source, edge.relation, edge.target)
                edges_deleted += 1
            else:
                self.put_edge(kept)
        for r in self._run(
            "MATCH (n:Entity) WHERE any(c IN n.chunk_ids WHERE c STARTS WITH $p) RETURN properties(n) AS n",
            p=prefix,
        ):
            node = _node(r["n"])
            remaining = [c for c in node.chunk_ids if not c.startswith(prefix)]
            if remaining:
                self.put_node(node.model_copy(update={"chunk_ids": remaining}))
            else:
                deg = self._run(
                    "MATCH (n:Entity {id: $id}) OPTIONAL MATCH (n)-[r]-() "
                    "WITH n, count(r) AS d DETACH DELETE n RETURN d", id=node.id,
                )
                edges_deleted += int(deg[0]["d"]) if deg else 0
                nodes_deleted += 1
        return nodes_deleted, edges_deleted

    def clear(self) -> None:
        self._run("MATCH (n:Entity) DETACH DELETE n")
