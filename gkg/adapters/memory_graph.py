"""In-memory ``GraphStore`` on a networkx ``MultiDiGraph`` (edge key = relation type)."""

from __future__ import annotations

import threading
from collections.abc import Iterable

import networkx as nx

from gkg.domain import Edge, Node


class NetworkXGraphStore:
    def __init__(self) -> None:
        self.g: nx.MultiDiGraph = nx.MultiDiGraph()
        self._lock = threading.RLock()

    def get_node(self, node_id: str) -> Node | None:
        data = self.g.nodes.get(node_id)
        return Node.model_validate(data["node"].model_dump()) if data else None

    def put_node(self, node: Node) -> None:
        with self._lock:
            self.g.add_node(node.id, node=node.model_copy(deep=True))

    def get_edge(self, source: str, relation: str, target: str) -> Edge | None:
        data = self.g.get_edge_data(source, target, key=relation)
        return data["edge"].model_copy(deep=True) if data else None

    def put_edge(self, edge: Edge) -> None:
        with self._lock:
            if edge.source not in self.g or edge.target not in self.g:
                raise KeyError(f"both endpoints must exist: {edge.key}")
            self.g.add_edge(edge.source, edge.target, key=edge.relation, edge=edge.model_copy(deep=True))

    def delete_node(self, node_id: str) -> None:
        with self._lock:
            if node_id in self.g:
                self.g.remove_node(node_id)

    def delete_edge(self, source: str, relation: str, target: str) -> None:
        with self._lock:
            if self.g.has_edge(source, target, key=relation):
                self.g.remove_edge(source, target, key=relation)

    def nodes(self) -> list[Node]:
        return [d["node"].model_copy(deep=True) for _, d in self.g.nodes(data=True)]

    def edges(self) -> list[Edge]:
        return [d["edge"].model_copy(deep=True) for _, _, d in self.g.edges(data=True)]

    def edges_of(self, node_id: str, direction: str, relations: Iterable[str] | None = None) -> list[Edge]:
        if node_id not in self.g:
            return []
        wanted = set(relations) if relations is not None else None
        view = self.g.out_edges(node_id, keys=True, data=True) if direction == "out" \
            else self.g.in_edges(node_id, keys=True, data=True)
        return [d["edge"].model_copy(deep=True) for _, _, k, d in view if wanted is None or k in wanted]

    def remove_provenance(self, doc_id: str) -> tuple[int, int]:
        prefix = doc_id + "#"
        nodes_deleted = edges_deleted = 0
        with self._lock:
            for u, v, k, d in list(self.g.edges(keys=True, data=True)):
                edge: Edge = d["edge"]
                if not any(c.startswith(prefix) for c in edge.chunk_ids):
                    continue
                kept = edge.without_doc(doc_id)
                if kept is None:
                    self.g.remove_edge(u, v, key=k)
                    edges_deleted += 1
                else:
                    d["edge"] = kept
            for n, d in list(self.g.nodes(data=True)):
                node: Node = d["node"]
                if not any(c.startswith(prefix) for c in node.chunk_ids):
                    continue
                remaining = [c for c in node.chunk_ids if not c.startswith(prefix)]
                if remaining:
                    d["node"] = node.model_copy(update={"chunk_ids": remaining})
                else:
                    edges_deleted += self.g.degree(n)
                    self.g.remove_node(n)
                    nodes_deleted += 1
        return nodes_deleted, edges_deleted

    def clear(self) -> None:
        with self._lock:
            self.g.clear()

    def close(self) -> None:
        return None
