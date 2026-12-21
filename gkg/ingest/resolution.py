"""Entity resolution: decide whether an extracted mention is an existing node or a new one.

Rules run in order of precision (docs/adr/0002-entity-resolution.md):

1. exact match on a normalised or space-free alias (same type)       "Auth Hub" = "AuthHub"
2. version guard: differing version tokens never merge                 DRP v2 != DRP v3
3. core match after dropping kind words                                "Atlas" = "Project Atlas"
4. acronym + same version                                              "DRP v3" = "Data Retention Policy v3"
5. descriptor suffix                                                   "Kestrel data platform" = "Kestrel"
6. person rules: initial + surname, nickname prefix, and a bare first name only when exactly one
   person with that first name is already mentioned in the same document
7. embedding similarity (character-trigram cosine) above a threshold, same type, same versions,
   and for people the same surname                                     typos, accents

Every decision is recorded with the rule that fired, so merges are auditable.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from gkg.domain import Node
from gkg.names import (
    acronym,
    compact,
    core,
    descriptor_suffix,
    norm,
    person_parts,
    trigram_cosine,
    versions,
)


@dataclass
class Decision:
    mention: str
    type: str
    node_id: str | None  # None -> create a new node
    rule: str
    score: float = 1.0


@dataclass
class EntityResolver:
    similarity_threshold: float = 0.88
    _nodes: dict[str, Node] = field(default_factory=dict)

    def load(self, nodes: list[Node]) -> None:
        self._nodes = {n.id: n for n in nodes}

    def add(self, node: Node) -> None:
        self._nodes[node.id] = node

    def remove(self, node_id: str) -> None:
        self._nodes.pop(node_id, None)

    def _names(self, node: Node) -> list[str]:
        return [node.name, *node.aliases]

    def resolve(self, mention: str, etype: str, aliases: list[str],
                doc_people: set[str] | None = None) -> list[Decision]:
        """Return every node this mention matches (more than one means the mention bridges two
        nodes that should be merged). An empty list means 'new entity'."""
        cands = [n for n in self._nodes.values() if n.type == etype]
        names = [mention, *aliases]
        hits: dict[str, Decision] = {}

        def hit(node: Node, rule: str, score: float = 1.0) -> None:
            if node.id not in hits:
                hits[node.id] = Decision(mention, etype, node.id, rule, score)

        for node in cands:
            node_names = self._names(node)
            node_norms = {norm(x) for x in node_names} | {compact(x) for x in node_names}
            if any(norm(x) in node_norms or compact(x) in node_norms for x in names):
                hit(node, "exact_alias")
        if hits:
            return list(hits.values())

        mv = versions(mention)
        for node in cands:
            for nn in self._names(node):
                if versions(nn) != mv:
                    continue  # version guard
                if etype != "Person":
                    if core(mention) and core(mention) == core(nn):
                        hit(node, "core_match")
                    elif acronym(nn) and len(acronym(nn)) >= 2 and core(mention) == acronym(nn):
                        hit(node, "acronym")
                    elif descriptor_suffix(mention, nn):
                        hit(node, "descriptor_suffix")
                else:
                    rule = _person_rule(mention, nn, node.id, doc_people or set())
                    if rule:
                        hit(node, rule)
        if hits:
            return list(hits.values())

        best: tuple[float, Node | None] = (0.0, None)
        for node in cands:
            for nn in self._names(node):
                if versions(nn) != mv:
                    continue
                if etype == "Person":
                    a, b = person_parts(mention), person_parts(nn)
                    if not a or not b or a[1] != b[1]:
                        continue
                score = trigram_cosine(mention, nn)
                if score > best[0]:
                    best = (score, node)
        if best[1] is not None and best[0] >= self.similarity_threshold:
            return [Decision(mention, etype, best[1].id, "embedding_similarity", round(best[0], 3))]
        return []


def _person_rule(mention: str, candidate: str, node_id: str, doc_people: set[str]) -> str | None:
    a, b = person_parts(mention), person_parts(candidate)
    if a and b and a[1] == b[1]:
        fa, fb = a[0], b[0]
        if len(fa) == 1 and fb.startswith(fa) or len(fb) == 1 and fa.startswith(fb):
            return "initial_surname"
        if len(fa) >= 3 and len(fb) >= 3 and (fa.startswith(fb) or fb.startswith(fa)):
            return "nickname_prefix"
    single = norm(mention).split()
    if len(single) == 1 and b and b[0] == single[0] and node_id in doc_people:
        return "first_name_in_doc"
    return None
