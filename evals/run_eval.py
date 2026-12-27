"""Graph vs vector vs hybrid on the bundled Halcyon corpus, plus extraction and resolution quality.

    python -m evals.run_eval                       # offline: fixture extraction + scripted fake LLM, gated
    python -m evals.run_eval --extractor rules     # ablation: weaker, rule-based extraction (no gate)
    python -m evals.run_eval --search              # search alone, with the real local models (no gate)
    python -m evals.run_eval --live                # real Claude for extraction and answering (costs money)

Offline numbers measure the pipeline (retrieval, resolution, linking, traversal, citations) with
a deterministic lexical reader standing in for the LLM. They are not a measure of Claude.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

from evals.metrics import aggregate, node_to_gold, prf, resolution_pairs, score_answer
from gkg.config import Settings
from gkg.container import build_container, resolve_path
from gkg.extraction.annotations import parse_annotations
from gkg.extraction.fixture import FixtureExtractor, RuleBasedExtractor
from gkg.names import norm
from gkg.observability import quiet_logging
from gkg.ports import Extractor
from gkg.text import chunk_document, load_corpus

MODES = ("vector", "graph", "hybrid")

# Hand-labelled subset used to score extraction (12 of 47 docs, one or more per doc family).
GOLD_SUBSET = [
    "org-003-reorg-2024", "org-004-payments-team", "org-008-fraud-analytics-team", "org-009-core-ledger-team",
    "org-010-security-office", "prod-001-halcyon-pay", "prod-006-kestrel", "proj-002-atlas-leadership-change",
    "proj-007-status-q2-2025", "pol-003-data-retention-v3", "pol-005-zero-trust-access", "evt-003-reorg-2024-faq",
]

# Offline quality gate (fixture extraction + scripted fake). Set a little under the measured values
# so a regression in resolution, linking, traversal or citation plumbing fails CI.
GATE = {
    "hybrid.overall.accuracy": 0.90,
    "graph.overall.accuracy": 0.85,
    "vector.overall.accuracy": 0.50,
    "hybrid.overall.citation_recall": 0.90,
    "graph.overall.edge_grounding": 0.95,
    "graph.unanswerable.accuracy": 1.0,
    "hybrid.unanswerable.accuracy": 1.0,
    "resolution.f1": 0.95,
    "extraction.rules.relations.f1": 0.15,
}


def extraction_quality(extractor: Extractor, docs_dir: Path, ann_path: Path) -> dict[str, Any]:
    ann = parse_annotations(ann_path)
    docs = {d.id: d for d in load_corpus(docs_dir)}
    ent_pred, ent_gold, rel_pred, rel_gold = set(), set(), set(), set()
    for doc_id in GOLD_SUBSET:
        a = ann[doc_id]
        for ge in a.entities:
            ent_gold.add((doc_id, ge.canonical, ge.type))
        for gr in a.relations:
            rel_gold.add((doc_id, a.canonical_of(gr.source), gr.relation, a.canonical_of(gr.target)))
        for chunk in chunk_document(docs[doc_id]):
            result, _ = extractor.extract(chunk)
            local = {e.name: (a.canonical_of(e.name) or f"?{norm(e.name)}") for e in result.entities}
            for e in result.entities:
                ent_pred.add((doc_id, local[e.name], e.type))
            for r in result.relations:
                rel_pred.add((doc_id, local.get(r.source, f"?{r.source}"), r.relation,
                              local.get(r.target, f"?{r.target}")))
    return {"entities": prf(ent_pred, ent_gold), "relations": prf(rel_pred, rel_gold)}


def compare_search(questions: list[dict[str, Any]]) -> None:
    """How often the four passages a question gets contain a document that supports the answer."""
    asked = [q for q in questions if q.get("support_docs")]
    print(f"Search alone, {len(asked)} questions that have supporting documents")
    print("| embeddings | reranker | first passage is right | any of 4 is right | share of support docs in 4 |")
    print("|---|---|---|---|---|")
    for embedder, reranker in (("hashing", "none"), ("hashing", "local"), ("fastembed", "none"),
                               ("fastembed", "local")):
        c = build_container(Settings(env="test", llm_provider="fake", extractor="fixture", graph_backend="memory",
                                     embedding_provider=embedder, reranker=reranker))  # type: ignore[arg-type]
        c.load_bundled_corpus()
        first = found = share = 0.0
        for q in asked:
            docs = [chunk.doc_id for chunk, _ in c.index.search(q["question"], 4)]
            gold = set(q["support_docs"])
            first += docs[0] in gold
            found += bool(gold & set(docs))
            share += len(gold & set(docs)) / len(gold)
        n = len(asked)
        print(f"| {embedder} | {reranker} | {first / n:.2f} | {found / n:.2f} | {share / n:.2f} |")


def _get(d: dict[str, Any], dotted: str) -> Any:
    cur: Any = d
    for part in dotted.split("."):
        cur = cur.get(part) if isinstance(cur, dict) else None
    return cur


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--extractor", choices=["fixture", "rules", "claude"], default=None)
    ap.add_argument("--live", action="store_true", help="real Claude calls (needs credentials)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-gate", action="store_true")
    ap.add_argument("--search", action="store_true", help="compare embeddings and reranking (needs [embeddings])")
    args = ap.parse_args(argv)
    quiet_logging()
    if args.search:
        path = resolve_path(Settings().questions_path)
        compare_search([json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()])
        return 0

    extractor_name = args.extractor or ("claude" if args.live else "fixture")
    settings = Settings(env="test", llm_provider="claude" if args.live else "fake",
                        extractor=extractor_name, graph_backend="memory",  # type: ignore[arg-type]
                        embedding_provider="hashing", reranker="none")
    c = build_container(settings)
    t0 = time.perf_counter()
    ingest = c.load_bundled_corpus()
    ingest_s = time.perf_counter() - t0

    ann_path = resolve_path(settings.annotations_path)
    ann = parse_annotations(ann_path)
    gold_map = node_to_gold(c.ingestion.resolution_log, ann)
    qtext = resolve_path(settings.questions_path).read_text(encoding="utf-8")
    questions = [json.loads(x) for x in qtext.splitlines() if x.strip()]

    results: dict[str, Any] = {}
    per_question: dict[str, list[dict[str, Any]]] = {}
    for mode in MODES:
        scores = []
        for q in questions:
            ans = c.engine.ask(q["question"], mode)
            scores.append(score_answer(q, ans, gold_map, c.graph, c.chunks, c.cost_usd(ans.usage)))
        results[mode] = aggregate(scores)
        per_question[mode] = [s.__dict__ for s in scores]

    corpus = resolve_path(settings.corpus_dir)
    quality = {
        "fixture": extraction_quality(FixtureExtractor.from_file(ann_path), corpus, ann_path),
        "rules": extraction_quality(RuleBasedExtractor(), corpus, ann_path),
    }
    resolution = resolution_pairs(c.ingestion.resolution_log, ann)
    summaries = c.communities.summaries(c.ingestion.version)

    report: dict[str, Any] = {
        "run": {
            "dataset": "bundled synthetic Halcyon corpus (47 docs, 40 questions)",
            "extractor": extractor_name, "llm": settings.llm_provider,
            "seed": settings.community_seed, "top_k": settings.top_k,
            "hardware": f"{platform.system()} {platform.machine()}, Python {platform.python_version()}, CPU only",
            "ingest_seconds": round(ingest_s, 3),
        },
        "ingest": ingest,
        "ingest_cost_usd": c.cost_usd(_usage_from(ingest)),
        "graph": {"nodes": len(c.graph.nodes()), "edges": len(c.graph.edges()), "communities": len(summaries),
                  "community_build_usage": c.communities.build_usage.model_dump()},
        "qa": results,
        "extraction": quality,
        "resolution": resolution,
        "per_question": per_question,
    }
    _print(report)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")

    if args.no_gate or args.live or extractor_name != "fixture":
        return 0
    flat = {"resolution": resolution, "extraction": quality, **results}
    failures = []
    for key, threshold in GATE.items():
        value = _get(flat, key)
        if value is None or value < threshold:
            failures.append(f"{key} = {value} < {threshold}")
    if failures:
        print("\nQUALITY GATE FAILED:\n  " + "\n  ".join(failures))
        return 1
    print("\nQuality gate passed.")
    return 0


def _usage_from(ingest: dict[str, Any]) -> Any:
    from gkg.domain import Usage

    return Usage.model_validate(ingest["usage"])


def _print(r: dict[str, Any]) -> None:
    print(f"Run: {r['run']}")
    g = r["graph"]
    print(f"Graph: {g['nodes']} nodes, {g['edges']} edges, {g['communities']} communities")
    ing = r["ingest"]
    print(f"Ingest: {ing['extraction_calls']} extraction calls, dropped={ing['dropped_relations']}, "
          f"est. cost ${r['ingest_cost_usd']}")
    types = ["overall", "single_hop", "multi_hop", "aggregation", "global", "temporal", "unanswerable"]
    print("\nAccuracy by question type")
    print("| type | n | " + " | ".join(MODES) + " |")
    print("|---|---|" + "---|" * len(MODES))
    for t in types:
        row = [str(r["qa"][m].get(t, {}).get("accuracy")) for m in MODES]
        print(f"| {t} | {r['qa']['vector'].get(t, {}).get('n')} | " + " | ".join(row) + " |")
    print("\nOverall")
    keys = ["mean_f1", "citation_precision", "citation_recall", "supported_rate", "edge_grounding",
            "mean_llm_calls", "mean_input_tokens", "mean_output_tokens", "mean_cost_usd", "mean_latency_ms"]
    print("| metric | " + " | ".join(MODES) + " |")
    print("|---|" + "---|" * len(MODES))
    for k in keys:
        print(f"| {k} | " + " | ".join(str(r["qa"][m]["overall"][k]) for m in MODES) + " |")
    print("\nExtraction on the hand-labelled subset (12 docs)")
    for name, q in r["extraction"].items():
        print(f"  {name}: entities {q['entities']}  relations {q['relations']}")
    print(f"Resolution (pairwise, all mentions): {r['resolution']}")


if __name__ == "__main__":
    sys.exit(main())
