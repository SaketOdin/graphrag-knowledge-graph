"""The typed graph schema (ontology). Extraction, storage and querying all validate against it.

Schema-first means the extractor may only emit these entity and relation types, and each
relation only between the endpoint types listed here (see docs/adr/0001-schema-first-extraction.md).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, get_args

EntityType = Literal["Person", "Organization", "Product", "Project", "Policy", "Event"]
RelationType = Literal[
    "WORKS_FOR",
    "REPORTS_TO",
    "LEADS",
    "OWNS",
    "PART_OF",
    "DEPENDS_ON",
    "DELIVERS",
    "GOVERNS",
    "SUPERSEDES",
    "AFFECTED",
]
Direction = Literal["out", "in"]

ENTITY_TYPES: tuple[str, ...] = get_args(EntityType)
RELATION_TYPES: tuple[str, ...] = get_args(RelationType)


@dataclass(frozen=True)
class RelationSpec:
    source: frozenset[str]
    target: frozenset[str]
    temporal: bool
    description: str
    keywords: tuple[str, ...]  # surface cues; used by the lexical reader and the rule extractor


def _s(*types: str) -> frozenset[str]:
    return frozenset(types)


RELATIONS: dict[str, RelationSpec] = {
    "WORKS_FOR": RelationSpec(_s("Person"), _s("Organization"), True,
                              "person is a member of a team or organization",
                              ("works", "worked", "work", "joins", "joined", "member", "engineer", "scientist")),
    "REPORTS_TO": RelationSpec(_s("Person"), _s("Person"), True, "person's line manager",
                               ("report", "reports", "reported")),
    "LEADS": RelationSpec(_s("Person"), _s("Organization", "Project"), True,
                          "person leads a team, department, company or project",
                          ("lead", "leads", "led", "leader", "leadership", "executive")),
    "OWNS": RelationSpec(_s("Organization", "Person"), _s("Product", "Policy", "Project"), True,
                         "accountable owner", ("own", "owns", "owned", "owner", "ownership")),
    "PART_OF": RelationSpec(_s("Organization"), _s("Organization"), True,
                            "team is part of a department or company", ("part", "departments", "department")),
    "DEPENDS_ON": RelationSpec(_s("Product", "Project"), _s("Product", "Project", "Organization"), False,
                               "runtime or delivery dependency",
                               ("depend", "depends", "dependent", "blocked", "used")),
    "DELIVERS": RelationSpec(_s("Project"), _s("Product"), False, "project builds or changes a product",
                             ("deliver", "delivers", "added", "adds", "builds", "migrates")),
    "GOVERNS": RelationSpec(_s("Policy"), _s("Product", "Project", "Organization"), False,
                            "policy applies to", ("govern", "governs", "governed", "according")),
    "SUPERSEDES": RelationSpec(_s("Policy"), _s("Policy"), True, "newer policy replaces older one",
                               ("supersede", "supersedes", "superseded", "replaces")),
    "AFFECTED": RelationSpec(_s("Event"), _s("Organization", "Product", "Project"), True,
                             "event affected", ("affect", "affected", "affects")),
}


def far_end_types(relation: str, direction: str) -> frozenset[str]:
    """Entity types reachable by following ``relation`` in ``direction`` from a node."""
    spec = RELATIONS[relation]
    return spec.target if direction == "out" else spec.source


def near_end_types(relation: str, direction: str) -> frozenset[str]:
    spec = RELATIONS[relation]
    return spec.source if direction == "out" else spec.target


def is_valid_triple(source_type: str, relation: str, target_type: str) -> bool:
    spec = RELATIONS.get(relation)
    return spec is not None and source_type in spec.source and target_type in spec.target


def describe_schema() -> str:
    lines = ["Entity types: " + ", ".join(ENTITY_TYPES), "Relations (source -> target):"]
    for name, spec in RELATIONS.items():
        lines.append(
            f"- {name}: {'|'.join(sorted(spec.source))} -> {'|'.join(sorted(spec.target))}"
            f" ({spec.description}{'; time-bounded' if spec.temporal else ''})"
        )
    return "\n".join(lines)


_MONTH = {"type": ["string", "null"], "description": "YYYY-MM if stated in the text, else null"}

# JSON schema sent to Claude as ``output_config.format`` for extraction. Enums keep the output
# inside the ontology; endpoint-type compatibility is checked in code afterwards.
EXTRACTION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["entities", "relations"],
    "properties": {
        "entities": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["name", "type", "aliases"],
                "properties": {
                    "name": {"type": "string", "description": "exactly as written in the text"},
                    "type": {"type": "string", "enum": list(ENTITY_TYPES)},
                    "aliases": {"type": "array", "items": {"type": "string"}},
                },
            },
        },
        "relations": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["source", "relation", "target", "valid_from", "valid_to", "evidence"],
                "properties": {
                    "source": {"type": "string"},
                    "relation": {"type": "string", "enum": list(RELATION_TYPES)},
                    "target": {"type": "string"},
                    "valid_from": _MONTH,
                    "valid_to": _MONTH,
                    "evidence": {"type": "string", "description": "verbatim quote from the text"},
                },
            },
        },
    },
}
