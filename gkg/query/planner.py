"""Plan validation (the safety boundary between a model's output and the graph) and a small
heuristic planner used by the offline fake for questions that have no scripted plan.

A plan is data, not code: a template name from a closed set plus typed parameters. Validation
checks every parameter against the schema before anything touches the store
(docs/adr/0003-safe-query-generation.md).
"""

from __future__ import annotations

import re
from typing import Any

from pydantic import ValidationError

from gkg.domain import Hop, QueryPlan
from gkg.schema import RELATIONS, far_end_types, near_end_types

MAX_HOPS = 3
MAX_TRANSITIVE_DEPTH = 4


class PlanRejected(ValueError):
    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason


def parse_plan(raw: dict[str, Any]) -> QueryPlan:
    try:
        plan = QueryPlan.model_validate(raw)
    except ValidationError as exc:
        raise PlanRejected("malformed", str(exc.errors()[:2])) from exc
    validate_plan(plan)
    return plan


def validate_plan(plan: QueryPlan) -> None:
    if plan.template in ("path", "history", "latest_version", "attribute") and not plan.anchor:
        raise PlanRejected("missing_anchor", plan.template)
    if plan.template == "path":
        if not 1 <= len(plan.hops) <= MAX_HOPS:
            raise PlanRejected("bad_hops", f"path needs 1-{MAX_HOPS} hops")
        reachable: frozenset[str] | None = None
        for hop in plan.hops:
            near = near_end_types(hop.relation, hop.direction)
            if reachable is not None and not (near & reachable):
                raise PlanRejected("incompatible_hops",
                                   f"{hop.relation}/{hop.direction} cannot start from {sorted(reachable)}")
            reachable = far_end_types(hop.relation, hop.direction)
            if hop.transitive:
                reachable = reachable | near if near & reachable else reachable
        if plan.target_type and reachable is not None and plan.target_type not in reachable:
            raise PlanRejected("unreachable_target", f"{plan.target_type} not in {sorted(reachable)}")
    if plan.template == "history":
        if len(plan.hops) != 1:
            raise PlanRejected("bad_hops", "history takes exactly one hop")
        if not RELATIONS[plan.hops[0].relation].temporal:
            raise PlanRejected("not_temporal", plan.hops[0].relation)
        if not plan.before and not plan.as_of:
            raise PlanRejected("missing_time", "history needs 'before' or 'as_of'")


# ------------------------------------------------------------------ heuristic fallback
_REL_CUES: list[tuple[re.Pattern[str], str, str]] = [
    (re.compile(r"\bwho (?:owns|owned)|\bwhich team owns|\bowner of|\bowned by"), "OWNS", "in"),
    (re.compile(r"\bwhat does .* own|\bwhich .* does .* own"), "OWNS", "out"),
    (re.compile(r"\bwho (?:leads|led|runs)|\bleader of|\bhead of"), "LEADS", "in"),
    (re.compile(r"\breport(?:s|ed)? to\b"), "REPORTS_TO", "out"),
    (re.compile(r"\bwhat does .* depend on|\bdependencies of"), "DEPENDS_ON", "out"),
    (re.compile(r"\bdepends? on\b|\bdependents\b"), "DEPENDS_ON", "in"),
    (re.compile(r"\bsupersede"), "SUPERSEDES", "out"),
    (re.compile(r"\bgoverns?\b"), "GOVERNS", "in"),
    (re.compile(r"\baffected\b"), "AFFECTED", "out"),
    (re.compile(r"\bwork(?:s|ed)? for\b|\bmembers? of\b"), "WORKS_FOR", "out"),
    (re.compile(r"\bpart of\b"), "PART_OF", "out"),
]


def heuristic_plan(question: str, anchor: str | None) -> QueryPlan:
    q = question.lower()
    if anchor is None:
        return QueryPlan(template="global", keywords=re.findall(r"[a-z]{4,}", q)[:6])
    for pattern, rel, direction in _REL_CUES:
        if pattern.search(q):
            return QueryPlan(template="path", anchor=anchor,
                             hops=[Hop(relation=rel, direction=direction)],  # type: ignore[arg-type]
                             aggregate="count" if q.startswith("how many") else "list",
                             answer_type=next(iter(sorted(far_end_types(rel, direction)))))  # type: ignore[arg-type]
    return QueryPlan(template="attribute", anchor=anchor, answer_type="Attribute",
                     keywords=[w for w in re.findall(r"[a-z]{4,}", q) if w not in anchor.lower()][:6])
