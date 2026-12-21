from __future__ import annotations

import pytest

from gkg.container import Container
from gkg.domain import Hop, QueryPlan
from gkg.query.planner import PlanRejected, parse_plan, validate_plan
from gkg.query.templates import TemplateExecutor, cypher_for


# ------------------------------------------------------------------ plan validation (safety boundary)
@pytest.mark.parametrize(("raw", "reason"), [
    ({"template": "cypher", "anchor": "x"}, "malformed"),
    ({"template": "path", "anchor": "x", "hops": [{"relation": "DETACH DELETE", "direction": "in"}]}, "malformed"),
    ({"template": "path", "anchor": "x", "hops": []}, "bad_hops"),
    ({"template": "path", "hops": [{"relation": "OWNS", "direction": "in"}]}, "missing_anchor"),
    ({"template": "path", "anchor": "x", "hops": [{"relation": "REPORTS_TO", "direction": "out"},
                                                  {"relation": "DEPENDS_ON", "direction": "out"}]},
     "incompatible_hops"),
    ({"template": "path", "anchor": "x", "hops": [{"relation": "OWNS", "direction": "in"}],
      "target_type": "Policy"}, "unreachable_target"),
    ({"template": "history", "anchor": "x", "hops": [{"relation": "DEPENDS_ON", "direction": "in"}],
      "before": "y"}, "not_temporal"),
    ({"template": "history", "anchor": "x", "hops": [{"relation": "OWNS", "direction": "in"}]}, "missing_time"),
    ({"template": "history", "anchor": "x", "hops": [{"relation": "OWNS", "direction": "in"}],
      "as_of": "2025-03'; MATCH (n) DELETE n"}, "malformed"),
])
def test_unsafe_or_invalid_plans_are_rejected(raw: dict[str, object], reason: str) -> None:
    with pytest.raises(PlanRejected) as exc:
        parse_plan(raw)
    assert exc.value.reason == reason


def test_cypher_rendering_is_parameterised() -> None:
    plan = QueryPlan(template="path", anchor="LedgerCore", target_type="Organization",
                     hops=[Hop(relation="DEPENDS_ON", direction="in", transitive=True),
                           Hop(relation="OWNS", direction="in")])
    validate_plan(plan)
    text = cypher_for(plan)
    assert "$anchor" in text and "LedgerCore" not in text and "<-[:DEPENDS_ON*1..4]-" in text


# ------------------------------------------------------------------ templates
def test_transitive_path(loaded: Container) -> None:
    plan = QueryPlan(template="path", anchor="LedgerCore", target_type="Organization",
                     hops=[Hop(relation="DEPENDS_ON", direction="in", transitive=True),
                           Hop(relation="OWNS", direction="in")])
    res = TemplateExecutor(loaded.graph).path("ledgercore", plan)
    assert {n.id for n in res.answers} == {"payments-team", "fraud-analytics-team", "mobile-team"}
    wallet_path = next(p for p in res.paths if p.edges[-1].source == "mobile-team")
    assert len(wallet_path.edges) == 3 and all(e.chunk_ids for e in wallet_path.edges)


def test_current_edges_only_unless_as_of(loaded: Container) -> None:
    plan = QueryPlan(template="path", anchor="x", hops=[Hop(relation="OWNS", direction="in")])
    ex = TemplateExecutor(loaded.graph)
    assert [n.id for n in ex.path("ledgercore", plan).answers] == ["core-ledger-team"]
    past = plan.model_copy(update={"as_of": "2024-01"})
    assert [n.id for n in ex.path("ledgercore", past).answers] == ["payments-team"]


def test_history_before_and_latest_version(loaded: Container) -> None:
    ex = TemplateExecutor(loaded.graph)
    plan = QueryPlan(template="history", anchor="x", hops=[Hop(relation="LEADS", direction="in")], before="y")
    assert [n.id for n in ex.history("project-atlas", plan, "marcus-bell").answers] == ["priya-raman"]
    latest = ex.latest_version("data-retention-policy-v1")
    assert latest.answers[0].id == "data-retention-policy-v3" and len(latest.paths[0].edges) == 2


# ------------------------------------------------------------------ linking
def test_linking_never_guesses_a_different_person(loaded: Container) -> None:
    lex = loaded.engine.lexicon()
    assert lex.link("Mark Bellamy").id == "mark-bellamy"  # type: ignore[union-attr]
    assert lex.link("Marcus Bellamy") is None
    assert lex.link("Project Zephyr") is None
    assert lex.link("Ledger Core").id == "ledgercore"  # type: ignore[union-attr]


# ------------------------------------------------------------------ engine modes
def test_graph_answer_has_path_citations(loaded: Container) -> None:
    ans = loaded.engine.ask("Which teams depend on LedgerCore, directly or indirectly?", "graph")
    assert set(ans.entity_ids) == {"payments-team", "fraud-analytics-team", "mobile-team"}
    assert ans.paths and ans.citations and ans.usage.llm_calls == 2


def test_graph_abstains_on_value_questions_but_hybrid_answers(loaded: Container) -> None:
    q = "What is the meal per diem in the Travel and Expense Policy?"
    assert loaded.engine.ask(q, "graph").abstained
    hybrid = loaded.engine.ask(q, "hybrid")
    assert not hybrid.abstained and "60 euros" in hybrid.text
    assert hybrid.citations[0].doc_id == "pol-008-travel-expense"


def test_unanswerable_abstains_in_every_mode(loaded: Container) -> None:
    for mode in ("vector", "graph", "hybrid"):
        assert loaded.engine.ask("Who leads Project Zephyr?", mode).abstained, mode


def test_global_question_uses_community_summaries(loaded: Container) -> None:
    ans = loaded.engine.ask("Give an overview of the payments and ledger area of Halcyon.", "graph")
    assert not ans.abstained and any("community" in n for n in ans.notes)
    first = loaded.communities.summaries(loaded.ingestion.version)
    assert first == loaded.communities.summaries(loaded.ingestion.version)  # deterministic, cached


def test_unscripted_question_uses_heuristic_plan(loaded: Container) -> None:
    ans = loaded.engine.ask("Who owns Kestrel?", "graph")
    assert ans.entity_ids == ["data-platform-team"]


def test_subgraph(loaded: Container) -> None:
    nodes, edges = loaded.engine.subgraph("notify", depth=1)
    ids = {n.id for n in nodes}
    assert {"notify", "mobile-team", "identity-team", "signalpost"} <= ids
    assert all(e.edges[0].chunk_ids for e in edges)
