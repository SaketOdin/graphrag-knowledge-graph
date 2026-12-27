"""Command line: ``gkg ingest | documents | delete | ask | explore | communities | serve``.

The in-memory store lives for one process, so ``ask``/``explore`` load the bundled corpus (or
``--docs``) first. With ``GKG_GRAPH_BACKEND=neo4j`` everything is kept in Neo4j between runs, and
the bundled corpus is only loaded into an empty graph (or with a plain ``gkg ingest``).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from gkg.config import Settings
from gkg.container import Container, build_container
from gkg.ingest.files import load_folder
from gkg.observability import quiet_logging
from gkg.query.templates import cypher_for


def _load(c: Container, docs: str | None, cmd: str) -> dict[str, object]:
    if docs:
        return c.ingestion.ingest(load_folder(Path(docs))).as_dict()
    if cmd == "ingest":
        return c.load_bundled_corpus()
    if cmd not in ("documents", "delete"):
        c.load_corpus_if_empty()
    return {}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="gkg")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_ing = sub.add_parser("ingest", help="extract and load documents, print the ingest report")
    p_ing.add_argument("--docs", help="a folder of PDF, Office, HTML, CSV, text or Markdown files")
    sub.add_parser("documents", help="list stored documents (Neo4j)")
    p_del = sub.add_parser("delete", help="remove a document and the facts only it stated (Neo4j)")
    p_del.add_argument("doc_id")
    p_ask = sub.add_parser("ask", help="answer a question")
    p_ask.add_argument("question")
    p_ask.add_argument("--mode", choices=["vector", "graph", "hybrid", "all"], default="hybrid")
    p_ask.add_argument("--docs")
    p_ask.add_argument("--json", action="store_true")
    p_ex = sub.add_parser("explore", help="print an entity's neighbourhood")
    p_ex.add_argument("entity")
    p_ex.add_argument("--depth", type=int, default=1)
    p_ex.add_argument("--docs")
    p_com = sub.add_parser("communities", help="print community summaries")
    p_com.add_argument("--docs")
    p_srv = sub.add_parser("serve", help="run the HTTP API")
    p_srv.add_argument("--port", type=int, default=8000)
    args = ap.parse_args(argv)

    if args.cmd == "serve":
        import uvicorn

        uvicorn.run("gkg.main:app", host="0.0.0.0", port=args.port)
        return 0

    quiet_logging()
    c = build_container(Settings())
    try:
        report = _load(c, getattr(args, "docs", None), args.cmd)
        if args.cmd == "ingest":
            print(json.dumps(report, indent=2))
            return 1 if report["failed"] else 0
        elif args.cmd == "documents":
            for d in c.graph.documents():
                print(f"{d.id}  v{d.version}  {d.chunks} passages  {d.title}")
        elif args.cmd == "delete":
            found = c.ingestion.delete(args.doc_id)
            print(f"{args.doc_id}: {'deleted' if found else 'not found'}")
            return 0 if found else 1
        elif args.cmd == "ask":
            modes = ["vector", "graph", "hybrid"] if args.mode == "all" else [args.mode]
            for mode in modes:
                ans = c.engine.ask(args.question, mode)
                if args.json:
                    print(ans.model_dump_json(indent=2))
                    continue
                print(f"[{mode}] {'(abstained) ' if ans.abstained else ''}{ans.text}")
                for p in ans.paths:
                    print(f"    path {p.id}: {p.render()}")
                for cit in ans.citations:
                    print(f"    cites {cit.chunk_id}" + (f" ({cit.location})" if cit.location else ""))
                if mode != "vector" and ans.plan:
                    print("    plan: " + ans.plan.model_dump_json(exclude_defaults=True))
                    print("    cypher: " + cypher_for(ans.plan).replace("\n", " "))
                print(f"    llm_calls={ans.usage.llm_calls} est_cost=${c.cost_usd(ans.usage)} "
                      f"latency={ans.latency_ms}ms")
        elif args.cmd == "explore":
            node = c.graph.get_node(args.entity) or c.engine.lexicon().link(args.entity)
            if node is None:
                print("unknown entity", file=sys.stderr)
                return 1
            nodes, edges = c.engine.subgraph(node.id, args.depth)
            print(f"{node.name} ({node.type}); {len(nodes)} nodes")
            for e in edges:
                pe = e.edges[0]
                when = f" [{pe.valid_from or '?'}..{pe.valid_to or 'now'}]" if pe.valid_from or pe.valid_to else ""
                print(f"  {e.render()}{when}  <- {', '.join(pe.chunk_ids)}")
        elif args.cmd == "communities":
            for s in c.communities.summaries(c.ingestion.refresh()):
                print(f"#{s.id} {s.title}\n  {s.summary}\n")
    finally:
        c.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
