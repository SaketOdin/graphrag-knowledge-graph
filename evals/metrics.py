"""Scoring for the QA comparison and for extraction/resolution quality."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
from typing import Any

from gkg.domain import Answer
from gkg.extraction.annotations import DocAnnotation
from gkg.ingest.pipeline import ResolutionRecord
from gkg.names import norm
from gkg.ports import ChunkStore, GraphStore
from gkg.text import contains_phrase, tokens


def node_to_gold(log: list[ResolutionRecord], ann: dict[str, DocAnnotation]) -> dict[str, str]:
    """Map predicted node ids to gold canonical ids by majority vote over the mentions merged
    into each node. Works for any extractor: unknown mentions are looked up corpus-wide."""
    global_index: dict[str, str] = {}
    for d in ann.values():
        for e in d.entities:
            global_index.setdefault(norm(e.mention), e.canonical)
            for a in e.aliases:
                global_index.setdefault(norm(a), e.canonical)
    votes: dict[str, Counter[str]] = defaultdict(Counter)
    for r in log:
        doc = ann.get(r.doc_id)
        canon = (doc.canonical_of(r.mention) if doc else None) or global_index.get(norm(r.mention))
        if canon:
            votes[r.node_id][canon] += 1
    return {nid: c.most_common(1)[0][0] for nid, c in votes.items()}


@dataclass
class QuestionScore:
    id: str
    type: str
    mode: str
    correct: bool
    f1: float
    abstained: bool
    cit_precision: float | None
    cit_recall: float | None
    supported: bool | None  # answer lexically present in cited evidence
    edge_grounding: float | None  # share of cited path edges grounded in their provenance chunks
    llm_calls: int
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    cost_usd: float
    latency_ms: float
    predicted: list[str]


def _f1(pred: set[str], gold: set[str]) -> float:
    if not pred and not gold:
        return 1.0
    tp = len(pred & gold)
    if not tp:
        return 0.0
    p, r = tp / len(pred), tp / len(gold)
    return 2 * p * r / (p + r)


def _names(graph: GraphStore, node_id: str) -> list[str]:
    n = graph.get_node(node_id)
    return [n.name, *n.aliases] if n else []


def score_answer(q: dict[str, Any], ans: Answer, gold_map: dict[str, str], graph: GraphStore,
                 chunks: ChunkStore, cost_usd: float) -> QuestionScore:
    gold = q["answer"]
    kind = gold["kind"]
    pred = {gold_map.get(i, f"?{i}") for i in ans.entity_ids}
    f1 = 0.0
    if kind == "abstain":
        correct = ans.abstained
        f1 = 1.0 if correct else 0.0
    elif ans.abstained:
        correct = False
    elif kind == "entities":
        f1 = _f1(pred, set(gold["ids"]))
        correct = pred == set(gold["ids"])
    elif kind == "count":
        correct = ans.count == gold["value"]
        f1 = 1.0 if correct else 0.0
    elif kind == "value":
        want = tokens(gold["value"])
        have = tokens(ans.text)
        correct = all(t in have for t in want)
        f1 = 1.0 if correct else 0.0
    else:  # summary
        must = gold["must_mention"]
        hit = [m for m in must if m in pred or any(contains_phrase(ans.text, nm)
                                                   for nid, c in gold_map.items() if c == m
                                                   for nm in _names(graph, nid))]
        f1 = len(hit) / len(must)
        correct = f1 >= 0.75

    cit_p = cit_r = None
    supported = None
    if kind != "abstain" and not ans.abstained:
        cited_docs = {c.doc_id for c in ans.citations}
        support = set(q["support_docs"])
        tp = len(cited_docs & support)
        cit_p = tp / len(cited_docs) if cited_docs else 0.0
        cit_r = tp / len(support) if support else 1.0
        evidence = " ".join(c.text for c in (chunks.get(x.chunk_id) for x in ans.citations) if c)
        if kind == "value":
            supported = bool(ans.text) and all(t in tokens(evidence) for t in tokens(ans.text)[:6])
        elif kind in ("entities", "count"):
            supported = bool(ans.entity_ids) and all(
                any(contains_phrase(evidence, nm) for nm in _names(graph, i)) for i in ans.entity_ids)

    grounding = None
    edges = [e for p in ans.paths for e in p.edges]
    if edges:
        ok = 0
        for e in edges:
            texts = [c.text for c in (chunks.get(cid) for cid in e.chunk_ids) if c]
            if any(any(contains_phrase(t, n) for n in _names(graph, e.source))
                   and any(contains_phrase(t, n) for n in _names(graph, e.target)) for t in texts):
                ok += 1
        grounding = ok / len(edges)

    u = ans.usage
    return QuestionScore(
        id=q["id"], type=q["type"], mode=ans.mode, correct=correct, f1=round(f1, 3), abstained=ans.abstained,
        cit_precision=cit_p, cit_recall=cit_r, supported=supported, edge_grounding=grounding,
        llm_calls=u.llm_calls, input_tokens=u.input_tokens, output_tokens=u.output_tokens,
        cache_read_tokens=u.cache_read_tokens, cost_usd=cost_usd, latency_ms=ans.latency_ms,
        predicted=sorted(pred) if kind != "value" else [ans.text[:80]],
    )


def _mean(xs: list[float]) -> float | None:
    return round(sum(xs) / len(xs), 3) if xs else None


def aggregate(scores: list[QuestionScore]) -> dict[str, Any]:
    def block(rows: list[QuestionScore]) -> dict[str, Any]:
        return {
            "n": len(rows),
            "accuracy": _mean([1.0 if r.correct else 0.0 for r in rows]),
            "mean_f1": _mean([r.f1 for r in rows]),
            "citation_precision": _mean([r.cit_precision for r in rows if r.cit_precision is not None]),
            "citation_recall": _mean([r.cit_recall for r in rows if r.cit_recall is not None]),
            "supported_rate": _mean([1.0 if r.supported else 0.0 for r in rows if r.supported is not None]),
            "edge_grounding": _mean([r.edge_grounding for r in rows if r.edge_grounding is not None]),
            "mean_llm_calls": _mean([float(r.llm_calls) for r in rows]),
            "mean_input_tokens": _mean([float(r.input_tokens + r.cache_read_tokens) for r in rows]),
            "mean_output_tokens": _mean([float(r.output_tokens) for r in rows]),
            "mean_cost_usd": round(sum(r.cost_usd for r in rows) / len(rows), 6) if rows else None,
            "mean_latency_ms": _mean([r.latency_ms for r in rows]),
        }

    out: dict[str, Any] = {"overall": block(scores)}
    for t in sorted({s.type for s in scores}):
        out[t] = block([s for s in scores if s.type == t])
    return out


# ------------------------------------------------------------------ extraction quality
def prf(pred: set[Any], gold: set[Any]) -> dict[str, float]:
    tp = len(pred & gold)
    p = tp / len(pred) if pred else 0.0
    r = tp / len(gold) if gold else 0.0
    return {"precision": round(p, 3), "recall": round(r, 3),
            "f1": round(2 * p * r / (p + r), 3) if p + r else 0.0, "tp": tp, "pred": len(pred), "gold": len(gold)}


def resolution_pairs(log: list[ResolutionRecord], ann: dict[str, DocAnnotation]) -> dict[str, float]:
    """Pairwise precision/recall of mention clustering (each (doc, mention) once)."""
    items: dict[tuple[str, str], tuple[str, str]] = {}
    for r in log:
        doc = ann.get(r.doc_id)
        canon = doc.canonical_of(r.mention) if doc else None
        if canon:
            items[(r.doc_id, r.mention)] = (r.node_id, canon)
    pred_pairs, gold_pairs = set(), set()
    for (a, (na, ca)), (b, (nb, cb)) in combinations(sorted(items.items()), 2):
        if na == nb:
            pred_pairs.add((a, b))
        if ca == cb:
            gold_pairs.add((a, b))
    res = prf(pred_pairs, gold_pairs)
    res["mentions"] = len(items)
    res["predicted_entities"] = len({v[0] for v in items.values()})
    res["gold_entities"] = len({v[1] for v in items.values()})
    return res
