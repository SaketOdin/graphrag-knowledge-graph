from __future__ import annotations

import pytest

from gkg.domain import Node
from gkg.ingest.resolution import EntityResolver
from gkg.names import acronym, core, trigram_cosine, versions


def _resolver(*nodes: tuple[str, str, str]) -> EntityResolver:
    r = EntityResolver()
    r.load([Node(id=i, name=n, type=t) for i, n, t in nodes])  # type: ignore[arg-type]
    return r


R = _resolver(
    ("drp-v2", "Data Retention Policy v2", "Policy"),
    ("drp-v3", "Data Retention Policy v3", "Policy"),
    ("rw-2021", "Remote Work Policy 2021", "Policy"),
    ("atlas", "Project Atlas", "Project"),
    ("kestrel", "Kestrel", "Product"),
    ("authhub", "AuthHub", "Product"),
    ("priya", "Priya Raman", "Person"),
    ("dan", "Daniel Okafor", "Person"),
    ("marcus", "Marcus Bell", "Person"),
    ("tomas", "Tomás Ortega", "Person"),
    ("fraud", "Fraud Analytics Team", "Organization"),
)


@pytest.mark.parametrize(("mention", "etype", "expected", "rule"), [
    ("Auth Hub", "Product", "authhub", "exact_alias"),
    ("Tomas Ortega", "Person", "tomas", "exact_alias"),
    ("Atlas", "Project", "atlas", "core_match"),
    ("Fraud Analytics", "Organization", "fraud", "core_match"),
    ("DRP v3", "Policy", "drp-v3", "acronym"),
    ("Kestrel data platform", "Product", "kestrel", "descriptor_suffix"),
    ("P. Raman", "Person", "priya", "initial_surname"),
    ("Dan Okafor", "Person", "dan", "nickname_prefix"),
])
def test_merge_rules(mention: str, etype: str, expected: str, rule: str) -> None:
    decisions = R.resolve(mention, etype, [])
    assert [d.node_id for d in decisions] == [expected]
    assert decisions[0].rule == rule


@pytest.mark.parametrize(("mention", "etype"), [
    ("Data Retention Policy v4", "Policy"),   # version guard
    ("Remote Work Policy 2025", "Policy"),    # year is a version
    ("Mark Bellamy", "Person"),               # similar, different surname
    ("Atlas", "Event"),                       # type mismatch
    ("Priya", "Person"),                      # bare first name without doc context
])
def test_no_merge(mention: str, etype: str) -> None:
    assert R.resolve(mention, etype, []) == []


def test_first_name_resolves_only_within_the_same_document() -> None:
    decisions = R.resolve("Priya", "Person", [], doc_people={"priya"})
    assert decisions[0].node_id == "priya" and decisions[0].rule == "first_name_in_doc"


def test_alias_bridging_returns_both_nodes() -> None:
    r = _resolver(("hpay", "HPay", "Product"), ("pay", "Halcyon Pay", "Product"))
    assert {d.node_id for d in r.resolve("Halcyon Pay", "Product", ["HPay"])} == {"hpay", "pay"}


def test_name_helpers() -> None:
    assert versions("Data Retention Policy v3") == {"v3"}
    assert acronym("Data Retention Policy v3") == "drp"
    assert core("the Project Atlas") == "atlas"
    assert trigram_cosine("LedgerCore", "LedgerCore") == pytest.approx(1.0)
    assert trigram_cosine("Mark Bellamy", "Marcus Bell") < 0.88
