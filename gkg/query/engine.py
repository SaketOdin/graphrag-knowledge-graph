"""Question answering in three modes over the same corpus:

* ``vector``: hybrid chunk retrieval + reader (the sibling repos' approach; the baseline).
* ``graph``: plan -> validate -> entity linking -> whitelisted template -> answer with path citations;
  global questions go to community summaries.
* ``hybrid``: graph first; vector chunks are added as supporting evidence, and when the graph cannot
  answer (value questions, empty traversals) the reader runs over the linked entity's provenance
  chunks plus vector hits.
"""

from __future__ import annotations

import time
from collections.abc import Callable

import structlog

from gkg.domain import Answer, Chunk, Citation, Draft, GraphPath, Node, QueryPlan, Usage
from gkg.observability import PLAN_REJECTIONS, QUESTION_LATENCY, QUESTIONS
from gkg.ports import ChunkStore, GraphStore, ReasoningLLM, VectorIndex
from gkg.query.communities import CommunityIndex
from gkg.query.lexicon import Lexicon
from gkg.query.planner import PlanRejected, validate_plan
from gkg.query.templates import TemplateExecutor, TemplateResult

log = structlog.get_logger(__name__)


class QueryEngine:
    def __init__(self, store: GraphStore, index: VectorIndex, chunks: ChunkStore, llm: ReasoningLLM,
                 communities: CommunityIndex, version: Callable[[], int], top_k: int = 4) -> None:
        self.store = store
        self.index = index
        self.chunks = chunks
        self.llm = llm
        self.communities = communities
        self._version = version
        self.top_k = top_k
        self._lexicon: tuple[int, Lexicon] | None = None

    def lexicon(self) -> Lexicon:
        v = self._version()
        if self._lexicon is None or self._lexicon[0] != v:
            self._lexicon = (v, Lexicon(self.store.nodes()))
        lex = self._lexicon[1]
        if hasattr(self.llm, "lexicon"):
            self.llm.lexicon = lex
        return lex

    # ------------------------------------------------------------------ entry point
    def ask(self, question: str, mode: str = "hybrid") -> Answer:
        t0 = time.perf_counter()
        lex = self.lexicon()
        usage = Usage(llm_calls=0)
        plan, plan_usage = self.llm.plan(question)
        if mode != "vector":
            usage.add(plan_usage)  # vector mode: the plan is only a reader hint offline (see README)
        notes: list[str] = []
        try:
            validate_plan(plan)
            plan_ok = True
        except PlanRejected as exc:
            PLAN_REJECTIONS.labels(reason=exc.reason).inc()
            notes.append(f"plan rejected: {exc}")
            plan_ok = False

        if mode == "vector":
            ans = self._vector(question, plan, lex, usage)
        elif not plan_ok:
            ans = Answer(question=question, mode="graph", abstained=True, text="I could not form a safe query.")
        else:
            ans = self._graph_or_hybrid(question, plan, lex, usage, hybrid=(mode == "hybrid"))
        ans.mode = mode  # type: ignore[assignment]
        ans.plan = plan
        ans.usage = usage
        ans.notes = notes + ans.notes
        ans.latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        QUESTIONS.labels(mode=mode, template=plan.template, outcome="abstain" if ans.abstained else "answer").inc()
        QUESTION_LATENCY.labels(mode=mode).observe(ans.latency_ms / 1000)
        return ans

    # ------------------------------------------------------------------ helpers
    def _cite_chunks(self, ids: list[str]) -> list[Citation]:
        out = []
        for cid in dict.fromkeys(ids):
            c = self.chunks.get(cid)
            if c is not None:
                out.append(Citation(chunk_id=c.id, doc_id=c.doc_id, quote=c.text[:160], location=c.location))
        return out

    def _finish(self, question: str, draft: Draft, lex: Lexicon, plan: QueryPlan, mode: str) -> Answer:
        hint = plan.answer_type if plan.answer_type not in ("Attribute", "Count", "Summary") else None
        ids: list[str] = []
        for name in draft.entity_names:
            n = lex.link(name, hint)
            if n and n.id not in ids:
                ids.append(n.id)
        count = len(draft.entity_names) if plan.aggregate == "count" and not draft.abstain else None
        return Answer(question=question, mode=mode, abstained=draft.abstain,  # type: ignore[arg-type]
                      text=draft.text, entity_ids=ids, entity_names=draft.entity_names, count=count)

    def _vector(self, question: str, plan: QueryPlan, lex: Lexicon, usage: Usage) -> Answer:
        hits = [c for c, _ in self.index.search(question, self.top_k)]
        draft, u = self.llm.answer_from_chunks(question, plan, hits, lex)
        usage.add(u)
        ans = self._finish(question, draft, lex, plan, "vector")
        ans.citations = self._cite_chunks(draft.cited)
        return ans

    def _run_template(self, plan: QueryPlan, lex: Lexicon) -> tuple[TemplateResult, dict[str, str], Node | None]:
        linked: dict[str, str] = {}
        anchor = lex.link(plan.anchor) if plan.anchor else None
        if plan.anchor and anchor is not None:
            linked[plan.anchor] = anchor.id
        if plan.template in ("attribute", "global") or anchor is None:
            res = TemplateResult()
            if plan.anchor and anchor is None:
                res.notes.append(f"could not link '{plan.anchor}' to any entity")
            return res, linked, anchor
        ex = TemplateExecutor(self.store)
        if plan.template == "path":
            return ex.path(anchor.id, plan), linked, anchor
        if plan.template == "history":
            before = lex.link(plan.before) if plan.before else None
            if plan.before:
                if before is None:
                    res = TemplateResult(notes=[f"could not link '{plan.before}'"])
                    return res, linked, anchor
                linked[plan.before] = before.id
            return ex.history(anchor.id, plan, before.id if before else None), linked, anchor
        return ex.latest_version(anchor.id), linked, anchor

    def _graph_or_hybrid(self, question: str, plan: QueryPlan, lex: Lexicon, usage: Usage,
                         hybrid: bool) -> Answer:
        mode = "hybrid" if hybrid else "graph"
        if plan.template == "global":
            summaries = self.communities.summaries(self._version())
            draft, u = self.llm.answer_global(question, plan, summaries, lex)
            usage.add(u)
            ans = self._finish(question, draft, lex, plan, mode)
            ans.notes.append(f"{len(summaries)} community summaries considered")
            if hybrid:
                hits = [c for c, _ in self.index.search(question, self.top_k)]
                ans.citations = self._cite_chunks([c.id for c in hits])
            return ans

        res, linked, anchor = self._run_template(plan, lex)
        if res.answers:
            draft, u = self.llm.answer_from_paths(question, plan, res.paths, res.answers)
            usage.add(u)
            ans = self._finish(question, draft, lex, plan, mode)
            if not draft.abstain:  # template answers are authoritative for entity ids
                ans.entity_ids = [n.id for n in res.answers]
                if plan.aggregate == "count":
                    ans.count = len(res.answers)
            cited = set(draft.cited) or {p.id for p in res.paths}
            ans.paths = [p for p in res.paths if p.id in cited]
            chunk_ids = [c for p in ans.paths for e in p.edges for c in e.chunk_ids]
            ans.citations = self._cite_chunks(chunk_ids)
            ans.linked, ans.notes = linked, res.notes
            return ans

        if not hybrid:
            reason = ("value questions need text; the graph stores no attribute values"
                      if plan.template == "attribute" else "no matching path in the graph")
            return Answer(question=question, mode="graph", abstained=True, text=f"Not answerable: {reason}.",
                          linked=linked, notes=res.notes)

        # hybrid fallback: reader over the anchor's provenance chunks + vector hits
        context: list[Chunk] = []
        if anchor is not None:
            for cid in anchor.chunk_ids[: self.top_k]:
                c = self.chunks.get(cid)
                if c is not None:
                    context.append(c)
        expanded = question if anchor is None else f"{question} {anchor.name}"
        for c, _ in self.index.search(expanded, self.top_k):
            if all(c.id != x.id for x in context):
                context.append(c)
        draft, u = self.llm.answer_from_chunks(question, plan, context, lex)
        usage.add(u)
        ans = self._finish(question, draft, lex, plan, mode)
        ans.citations = self._cite_chunks(draft.cited)
        ans.linked = linked
        ans.notes = [*res.notes, "graph had no answer; fell back to text over linked-entity and vector chunks"]
        return ans

    def subgraph(self, node_id: str, depth: int = 1, limit: int = 200) -> tuple[list[Node], list[GraphPath]]:
        """Neighbourhood for the explore endpoint (returned as nodes + single-edge paths)."""
        ex = TemplateExecutor(self.store)
        seen = {node_id}
        frontier = [node_id]
        edges = {}
        for _ in range(max(1, min(depth, 3))):
            nxt = []
            for nid in frontier:
                for direction in ("out", "in"):
                    for e in self.store.edges_of(nid, direction):
                        edges[e.key] = e
                        other = e.target if direction == "out" else e.source
                        if other not in seen and len(seen) < limit:
                            seen.add(other)
                            nxt.append(other)
            frontier = nxt
        nodes = [n for n in (self.store.get_node(i) for i in sorted(seen)) if n is not None]
        keep = {n.id for n in nodes}
        paths = [GraphPath(id=f"e{i}", edges=[ex._path_edge(e)])
                 for i, e in enumerate(sorted(edges.values(), key=lambda e: e.key))
                 if e.source in keep and e.target in keep]
        return nodes, paths
