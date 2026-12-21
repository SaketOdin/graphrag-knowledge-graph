"""Whitelisted graph query templates, executed over the ``GraphStore`` port only.

Each template has an equivalent parameterised Cypher form (``cypher_for``) that is shown to the
caller for transparency; execution itself goes through the port, so the in-memory and Neo4j
stores return identical results.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from gkg.domain import Edge, GraphPath, Hop, Node, PathEdge, QueryPlan
from gkg.ports import GraphStore
from gkg.query.planner import MAX_TRANSITIVE_DEPTH


@dataclass
class TemplateResult:
    answers: list[Node] = field(default_factory=list)
    paths: list[GraphPath] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


class TemplateExecutor:
    def __init__(self, store: GraphStore) -> None:
        self.store = store
        self._names: dict[str, Node] = {}

    def _node(self, node_id: str) -> Node | None:
        if node_id not in self._names:
            n = self.store.get_node(node_id)
            if n is None:
                return None
            self._names[node_id] = n
        return self._names[node_id]

    def _path_edge(self, e: Edge) -> PathEdge:
        s, t = self._node(e.source), self._node(e.target)
        return PathEdge(source=e.source, source_name=s.name if s else e.source, relation=e.relation,
                        target=e.target, target_name=t.name if t else e.target,
                        valid_from=e.valid_from, valid_to=e.valid_to, chunk_ids=sorted(set(e.chunk_ids)))

    def _step(self, node_id: str, hop: Hop, as_of: str | None) -> list[tuple[str, Edge]]:
        out = []
        for e in self.store.edges_of(node_id, hop.direction, [hop.relation]):
            ok = e.active_at(as_of) if as_of else e.current()
            if ok:
                out.append((e.target if hop.direction == "out" else e.source, e))
        return sorted(out, key=lambda x: x[0])

    # ------------------------------------------------------------------ path
    def path(self, anchor: str, plan: QueryPlan) -> TemplateResult:
        frontier: dict[str, list[Edge]] = {anchor: []}
        for hop in plan.hops:
            nxt: dict[str, list[Edge]] = {}
            layer = dict(frontier)
            for _ in range(MAX_TRANSITIVE_DEPTH if hop.transitive else 1):
                new: dict[str, list[Edge]] = {}
                for nid, trail in layer.items():
                    for far, e in self._step(nid, hop, plan.as_of):
                        if far == anchor or far in nxt or far in new:
                            continue
                        new[far] = [*trail, e]
                nxt.update(new)
                layer = new
                if not layer:
                    break
            frontier = nxt
        res = TemplateResult()
        for i, (nid, trail) in enumerate(sorted(frontier.items())):
            node = self._node(nid)
            if node is None or (plan.target_type and node.type != plan.target_type):
                continue
            res.answers.append(node)
            res.paths.append(GraphPath(id=f"p{i + 1}", edges=[self._path_edge(e) for e in trail], start=anchor))
        return res

    # ------------------------------------------------------------------ history
    def history(self, anchor: str, plan: QueryPlan, before: str | None) -> TemplateResult:
        hop = plan.hops[0]
        edges = self.store.edges_of(anchor, hop.direction, [hop.relation])
        far = (lambda e: e.target) if hop.direction == "out" else (lambda e: e.source)
        res = TemplateResult()
        chosen: list[Edge] = []
        if plan.as_of:
            chosen = [e for e in edges if e.active_at(plan.as_of)]
        elif before:
            ref = next((e for e in edges if far(e) == before), None)
            if ref is None:
                res.notes.append("reference entity has no such relation with the anchor")
                return res
            ended = [e for e in edges if far(e) != before and e.valid_to is not None
                     and (ref.valid_from is None or e.valid_to <= ref.valid_from)]
            if ended:
                latest_end = max(e.valid_to or "" for e in ended)
                chosen = [e for e in ended if e.valid_to == latest_end]
        for i, e in enumerate(sorted(chosen, key=lambda e: far(e))):
            node = self._node(far(e))
            if node is not None:
                res.answers.append(node)
                res.paths.append(GraphPath(id=f"p{i + 1}", edges=[self._path_edge(e)], start=anchor))
        return res

    # ------------------------------------------------------------------ latest version
    def latest_version(self, anchor: str) -> TemplateResult:
        trail: list[Edge] = []
        current = anchor
        seen = {anchor}
        while True:
            newer = [e for e in self.store.edges_of(current, "in", ["SUPERSEDES"]) if e.source not in seen]
            if not newer:
                break
            e = sorted(newer, key=lambda x: (x.valid_from or "", x.source))[-1]
            trail.append(e)
            current = e.source
            seen.add(current)
        node = self._node(current)
        res = TemplateResult()
        if node is not None:
            res.answers.append(node)
            res.paths.append(GraphPath(id="p1", edges=[self._path_edge(e) for e in trail], start=anchor))
        return res


def cypher_for(plan: QueryPlan) -> str:
    """Human-readable, parameterised Cypher equivalent of a validated plan (display only)."""
    if plan.template == "path":
        parts = ["MATCH (a:Entity {id: $anchor})"]
        prev = "a"
        for i, hop in enumerate(plan.hops, 1):
            rng = f"*1..{MAX_TRANSITIVE_DEPTH}" if hop.transitive else ""
            arrow = (f"-[:{hop.relation}{rng}]->" if hop.direction == "out" else f"<-[:{hop.relation}{rng}]-")
            label = f":{plan.target_type}" if plan.target_type and i == len(plan.hops) else ""
            parts.append(f"MATCH ({prev}){arrow}(n{i}{label})")
            prev = f"n{i}"
        ret = f"count(DISTINCT {prev})" if plan.aggregate == "count" else f"DISTINCT {prev}"
        return "\n".join(parts) + f"\nRETURN {ret}"
    if plan.template == "history":
        hop = plan.hops[0]
        arrow = f"-[r:{hop.relation}]->" if hop.direction == "out" else f"<-[r:{hop.relation}]-"
        return f"MATCH (a:Entity {{id: $anchor}}){arrow}(n)\nRETURN n, r.froms, r.tos ORDER BY r.tos"
    if plan.template == "latest_version":
        return "MATCH p = (newest:Policy)-[:SUPERSEDES*0..]->(a:Entity {id: $anchor})\n" \
               "WHERE NOT ()-[:SUPERSEDES]->(newest)\nRETURN newest"
    return f"// {plan.template}: no graph query (answered from community summaries or text)"
