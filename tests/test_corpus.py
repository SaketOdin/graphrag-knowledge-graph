"""The bundled corpus, fixtures and question set are internally consistent."""

from __future__ import annotations

import json
from collections import Counter

from gkg.extraction.annotations import parse_annotations
from gkg.query.planner import parse_plan
from gkg.schema import RELATIONS, is_valid_triple
from gkg.text import contains_phrase, load_corpus
from tests.conftest import ROOT

DOCS = {d.id: d for d in load_corpus(ROOT / "data" / "corpus")}
ANN = parse_annotations(ROOT / "data" / "annotations.txt")
QUESTIONS = [json.loads(x) for x in (ROOT / "evals" / "questions.jsonl").read_text(encoding="utf-8").splitlines()]


def test_corpus_size_and_every_doc_annotated() -> None:
    assert 40 <= len(DOCS) <= 60
    assert set(ANN) == set(DOCS)


def test_annotations_are_grounded_and_schema_valid() -> None:
    for doc_id, a in ANN.items():
        text = " ".join(DOCS[doc_id].text.split())
        types = {e.mention: e.type for e in a.entities}
        for e in a.entities:
            assert contains_phrase(text, e.mention), (doc_id, e.mention)
        for r in a.relations:
            assert r.relation in RELATIONS, (doc_id, r)
            assert r.evidence in text, (doc_id, r.evidence)
            assert r.source in types and r.target in types, (doc_id, r)
            assert is_valid_triple(types[r.source], r.relation, types[r.target]), (doc_id, r)


def test_question_set_shape_and_scripted_plans_validate() -> None:
    assert len(QUESTIONS) == 40
    counts = Counter(q["type"] for q in QUESTIONS)
    assert counts["single_hop"] == 10 and counts["multi_hop"] == 10 and counts["temporal"] == 7
    assert counts["unanswerable"] == 5 and counts["aggregation"] + counts["global"] == 8
    canon = {e.canonical for a in ANN.values() for e in a.entities}
    for q in QUESTIONS:
        parse_plan(q["scripted_plan"])  # every scripted plan passes the same validation as Claude's
        if q["answer"]["kind"] == "entities":
            assert set(q["answer"]["ids"]) <= canon, q["id"]
        for d in q["support_docs"]:
            assert d in DOCS, (q["id"], d)


def test_fixture_values_do_not_look_like_secrets() -> None:
    blob = (ROOT / ".env.example").read_text(encoding="utf-8")
    assert "sk-ant" not in blob
