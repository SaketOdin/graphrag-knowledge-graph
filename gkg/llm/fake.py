"""Scripted fake LLM for CI and offline demos. No network, deterministic.

* ``plan``: returns a scripted plan for known questions (``evals/questions.jsonl`` carries the
  plan Claude would be expected to produce), else a keyword heuristic. Plans then go through the
  same validation as Claude's.
* ``answer_from_chunks``: the lexical reader (``gkg.query.reader``).
* ``answer_from_paths``: lists the template's answer entities and cites every path.
* ``summarize_community`` / ``answer_global``: template text from the community's entities.

Usage is estimated from word counts (``Usage.estimated = True``) so cost comparisons between
modes are like-for-like; they are not real token counts.
"""

from __future__ import annotations

import re
from collections import Counter

from gkg.domain import Chunk, CommunitySummary, Draft, Edge, GraphPath, Node, QueryPlan, Usage
from gkg.llm import prompts
from gkg.query import reader
from gkg.query.lexicon import Lexicon
from gkg.query.planner import heuristic_plan
from gkg.text import content_tokens, estimate_tokens


def _key(question: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", question.lower()))


def _usage(prompt: str, output: str, system: str) -> Usage:
    return Usage(llm_calls=1, input_tokens=estimate_tokens(prompt), output_tokens=estimate_tokens(output),
                 cache_read_tokens=estimate_tokens(system), estimated=True)


class ScriptedLLM:
    name = "fake"

    def __init__(self, scripted_plans: dict[str, dict[str, object]] | None = None) -> None:
        self._plans = {_key(q): p for q, p in (scripted_plans or {}).items()}
        self.lexicon: Lexicon | None = None  # set by the engine for heuristic anchoring

    def plan(self, question: str) -> tuple[QueryPlan, Usage]:
        raw = self._plans.get(_key(question))
        if raw is not None:
            plan = QueryPlan.model_validate(raw)
        else:
            anchor = None
            if self.lexicon is not None:
                ids = self.lexicon.ids_in(question)
                anchor = self.lexicon.nodes[ids[0]].name if ids else None
            plan = heuristic_plan(question, anchor)
        return plan, _usage(question, plan.model_dump_json(), prompts.PLAN_SYSTEM)

    def answer_from_chunks(self, question: str, plan: QueryPlan, chunks: list[Chunk],
                           lexicon: Lexicon) -> tuple[Draft, Usage]:
        draft = reader.read(question, plan, chunks, lexicon)
        context = "\n\n".join(f"[{c.id}] {c.text}" for c in chunks)
        return draft, _usage(f"{question}\n{context}", draft.text, prompts.ANSWER_SYSTEM)

    def answer_from_paths(self, question: str, plan: QueryPlan, paths: list[GraphPath],
                          answers: list[Node]) -> tuple[Draft, Usage]:
        context = "\n".join(f"[{p.id}] {p.render()}" for p in paths)
        if not answers:
            draft = Draft(abstain=True, text="The knowledge graph has no path that answers this.")
        else:
            names = [n.name for n in answers]
            text = str(len(names)) if plan.aggregate == "count" else ", ".join(names)
            draft = Draft(text=text, entity_names=names, cited=[p.id for p in paths])
        return draft, _usage(f"{question}\n{context}", draft.text, prompts.ANSWER_SYSTEM)

    def summarize_community(self, community_id: int, nodes: list[Node],
                            edges: list[Edge]) -> tuple[CommunitySummary, Usage]:
        degree: Counter[str] = Counter()
        for e in edges:
            degree[e.source] += 1
            degree[e.target] += 1
        by_id = {n.id: n for n in nodes}
        ranked = sorted(nodes, key=lambda n: (-degree[n.id], n.name))
        key = [n.name for n in ranked[:6]]
        rels = Counter(e.relation for e in edges)
        facts = [f"{by_id[e.source].name} {e.relation} {by_id[e.target].name}"
                 for e in sorted(edges, key=lambda e: (-degree[e.source], e.source))[:8]]
        summary = (f"{len(nodes)} entities centred on {', '.join(key[:3])}. "
                   f"Members: {', '.join(n.name for n in ranked)}. "
                   f"Main relations: {', '.join(f'{r} x{c}' for r, c in rels.most_common(4))}. "
                   f"Facts: {'; '.join(facts)}.")
        s = CommunitySummary(id=community_id, title=f"Community around {key[0]}", summary=summary,
                             member_ids=[n.id for n in nodes], key_entities=key)
        prompt = "\n".join(facts) + "\n" + ", ".join(n.name for n in nodes)
        return s, _usage(prompt, summary, prompts.SUMMARY_SYSTEM)

    def answer_global(self, question: str, plan: QueryPlan, summaries: list[CommunitySummary],
                      lexicon: Lexicon) -> tuple[Draft, Usage]:
        q = set(content_tokens(question)) | {t for k in plan.keywords for t in content_tokens(k)}
        scored = []
        for s in summaries:
            overlap = len(q & set(content_tokens(s.summary + " " + s.title)))
            if overlap:
                scored.append((overlap, s))
        scored.sort(key=lambda x: (-x[0], x[1].id))
        top = [s for _, s in scored[:2]]
        if not top:
            return Draft(abstain=True, text="No community summary is relevant."), Usage()
        names: list[str] = []
        for s in top:
            for k in s.key_entities:
                if k not in names:
                    names.append(k)
        text = " ".join(s.summary for s in top)
        prompt = question + "\n" + "\n".join(s.summary for s in summaries)  # map step reads all
        return (Draft(text=text, entity_names=names, cited=[f"community:{s.id}" for s in top]),
                _usage(prompt, text, prompts.ANSWER_SYSTEM))
