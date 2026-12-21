"""Pure merge rules for nodes and edges (adapters stay dumb; both stores get identical results)."""

from __future__ import annotations

from gkg.domain import Edge, Node
from gkg.names import norm


def _union(a: list[str], b: list[str]) -> list[str]:
    out = list(a)
    for x in b:
        if x not in out:
            out.append(x)
    return out


def merge_node(existing: Node, incoming: Node, prefer_incoming_name: bool = False) -> Node:
    names = _union([existing.name, *existing.aliases], [incoming.name, *incoming.aliases])
    name = incoming.name if prefer_incoming_name else existing.name
    aliases: list[str] = []
    seen = {norm(name)}
    for n in names:
        if norm(n) not in seen:
            aliases.append(n)
            seen.add(norm(n))
    return Node(id=existing.id, name=name, type=existing.type, aliases=aliases,
                chunk_ids=_union(existing.chunk_ids, incoming.chunk_ids))


def merge_edge(existing: Edge, incoming: Edge) -> Edge:
    """Same (source, relation, target) asserted again: keep every distinct assertion."""
    rows = existing.assertions()
    for r in incoming.assertions():
        if r not in rows:
            rows.append(r)
    return existing.with_assertions(rows)


def repoint(edge: Edge, old: str, new: str) -> Edge:
    return Edge(
        source=new if edge.source == old else edge.source,
        relation=edge.relation,
        target=new if edge.target == old else edge.target,
        chunk_ids=edge.chunk_ids, evidence=edge.evidence, froms=edge.froms, tos=edge.tos,
    )
