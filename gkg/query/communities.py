"""GraphRAG-style global search: Louvain communities over the entity graph, one summary per
community (cached per graph version), then map-reduce over the relevant summaries."""

from __future__ import annotations

import threading

import networkx as nx

from gkg.domain import CommunitySummary, Usage
from gkg.ports import GraphStore, ReasoningLLM


class CommunityIndex:
    def __init__(self, store: GraphStore, llm: ReasoningLLM, seed: int = 42, resolution: float = 1.0) -> None:
        self.store = store
        self.llm = llm
        self.seed = seed
        self.resolution = resolution
        self._version = -1
        self._summaries: list[CommunitySummary] = []
        self._membership: dict[str, int] = {}
        self.build_usage = Usage(llm_calls=0)
        self._lock = threading.Lock()

    def summaries(self, version: int) -> list[CommunitySummary]:
        with self._lock:
            if version != self._version:
                self._build()
                self._version = version
            return list(self._summaries)

    def community_of(self, node_id: str) -> int | None:
        return self._membership.get(node_id)

    def _build(self) -> None:
        nodes = {n.id: n for n in self.store.nodes()}
        edges = self.store.edges()
        g = nx.Graph()
        g.add_nodes_from(nodes)
        for e in edges:
            w = 1.0 if e.valid_to is None else 0.5  # historical facts bind communities less
            if g.has_edge(e.source, e.target):
                g[e.source][e.target]["weight"] += w
            else:
                g.add_edge(e.source, e.target, weight=w)
        parts = nx.community.louvain_communities(g, weight="weight", resolution=self.resolution, seed=self.seed)
        parts = sorted((sorted(p) for p in parts), key=lambda p: (-len(p), p[0]))
        self._summaries, self._membership = [], {}
        self.build_usage = Usage(llm_calls=0)
        for cid, members in enumerate(parts):
            for m in members:
                self._membership[m] = cid
            if len(members) < 2:
                continue
            member_set = set(members)
            c_edges = [e for e in edges if e.source in member_set and e.target in member_set]
            summary, usage = self.llm.summarize_community(cid, [nodes[m] for m in members], c_edges)
            self.build_usage.add(usage)
            self._summaries.append(summary)
