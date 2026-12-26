"""In-memory ``GraphStore`` on a networkx ``MultiDiGraph`` (edge key = relation type)."""

from __future__ import annotations

import threading
from collections.abc import Iterable, Iterator
from contextlib import contextmanager

import networkx as nx

from gkg.domain import Chunk, DocumentInfo, Edge, Node


class NetworkXGraphStore:
    def __init__(self) -> None:
        self.g: nx.MultiDiGraph = nx.MultiDiGraph()
        self._docs: dict[str, tuple[DocumentInfo, list[tuple[Chunk, list[float]]]]] = {}
        self._version = 0
        self._lock = threading.RLock()  # also taken to read, so readers never see half a change

    @contextmanager
    def transaction(self) -> Iterator[None]:
        with self._lock:
            before = self.g.copy(), dict(self._docs), self._version
            try:
                yield
            except BaseException:
                self.g, self._docs, self._version = before
                raise

    def version(self) -> int:
        with self._lock:
            return self._version

    def bump_version(self) -> int:
        with self._lock:
            self._version += 1
            return self._version

    # -- documents
    def documents(self) -> list[DocumentInfo]:
        with self._lock:
            return [info for _, (info, _) in sorted(self._docs.items())]

    def get_document(self, doc_id: str) -> DocumentInfo | None:
        with self._lock:
            found = self._docs.get(doc_id)
            return found[0] if found else None

    def put_document(self, info: DocumentInfo, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        with self._lock:
            self._docs[info.id] = (info, list(zip(chunks, vectors, strict=True)))

    def delete_document(self, doc_id: str) -> None:
        with self._lock:
            self._docs.pop(doc_id, None)

    def stored_chunks(self) -> list[tuple[Chunk, list[float]]]:
        with self._lock:
            return [row for _, (_, rows) in sorted(self._docs.items()) for row in rows]

    # -- graph

    def get_node(self, node_id: str) -> Node | None:
        with self._lock:
            data = self.g.nodes.get(node_id)
            return Node.model_validate(data["node"].model_dump()) if data else None

    def put_node(self, node: Node) -> None:
        with self._lock:
            self.g.add_node(node.id, node=node.model_copy(deep=True))

    def get_edge(self, source: str, relation: str, target: str) -> Edge | None:
        with self._lock:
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
        with self._lock:
            return [d["node"].model_copy(deep=True) for _, d in self.g.nodes(data=True)]

    def edges(self) -> list[Edge]:
        with self._lock:
            return [d["edge"].model_copy(deep=True) for _, _, d in self.g.edges(data=True)]

    def edges_of(self, node_id: str, direction: str, relations: Iterable[str] | None = None) -> list[Edge]:
        wanted = set(relations) if relations is not None else None
        with self._lock:
            if node_id not in self.g:
                return []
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
            self._docs.clear()
            self._version += 1

    def close(self) -> None:
        return None
