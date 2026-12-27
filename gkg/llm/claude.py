"""Claude adapters (official ``anthropic`` SDK) for the ``Extractor`` and ``ReasoningLLM`` ports.

Every request: ``client.beta.messages.create`` with ``model="claude-opus-5-5"``,
``thinking={"type": "adaptive"}``, an explicit ``output_config={"effort": ..., "format": {json_schema}}``
(structured outputs), ``betas=["server-side-fallback-2026-07-01"]`` and ``fallbacks="default"``.
The static system prompt carries ``cache_control``. ``stop_reason`` is checked before any content
is used. No sampling parameters, no ``budget_tokens``, no prefill, no forced ``tool_choice``.
These are single-turn structured calls (no tool loop), so there are no assistant turns to pass back.
"""

from __future__ import annotations

import html
import json
from typing import Any
from xml.sax.saxutils import quoteattr

from pydantic import ValidationError

from gkg.domain import (
    Chunk,
    CommunitySummary,
    Draft,
    Edge,
    ExtractionResult,
    GraphPath,
    Node,
    QueryPlan,
    Usage,
)
from gkg.llm import prompts
from gkg.query.lexicon import Lexicon
from gkg.schema import EXTRACTION_SCHEMA

FALLBACK_BETA = "server-side-fallback-2026-07-01"


class ModelError(RuntimeError):
    pass


class ModelRefusal(ModelError):
    pass


class ModelTruncated(ModelError):
    pass


def _usage(resp: Any) -> Usage:
    u = getattr(resp, "usage", None)
    return Usage(
        llm_calls=1,
        input_tokens=(getattr(u, "input_tokens", 0) or 0) + (getattr(u, "cache_creation_input_tokens", 0) or 0),
        output_tokens=getattr(u, "output_tokens", 0) or 0,
        cache_read_tokens=getattr(u, "cache_read_input_tokens", 0) or 0,
        estimated=False,
    )


class ClaudeClient:
    """Thin wrapper that owns the request conventions and the stop_reason checks."""

    def __init__(self, model: str = "claude-opus-5-5", effort: str = "medium", max_tokens: int = 16000,
                 fallbacks: bool = True, client: Any = None) -> None:
        if client is None:
            from anthropic import Anthropic

            client = Anthropic()  # zero-arg: ANTHROPIC_API_KEY or an `ant auth login` profile
        self._client = client
        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens
        self.fallbacks = fallbacks

    def structured(self, system: str, user: str, schema: dict[str, Any],
                   effort: str | None = None) -> tuple[dict[str, Any], Usage]:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": effort or self.effort,
                              "format": {"type": "json_schema", "schema": schema}},
            "system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            "messages": [{"role": "user", "content": user}],
        }
        if self.fallbacks:
            kwargs["betas"] = [FALLBACK_BETA]
            kwargs["fallbacks"] = "default"
        resp = self._client.beta.messages.create(**kwargs)
        usage = _usage(resp)
        stop = getattr(resp, "stop_reason", None)
        if stop == "refusal":
            raise ModelRefusal("model declined the request")
        if stop in ("max_tokens", "model_context_window_exceeded"):
            raise ModelTruncated(f"output truncated (stop_reason={stop})")
        if stop == "pause_turn":
            raise ModelError("unexpected pause_turn on a request without server tools")
        text = "".join(b.text for b in resp.content if getattr(b, "type", None) == "text")
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ModelError("structured output was not valid JSON") from exc
        if not isinstance(data, dict):
            raise ModelError("expected a JSON object")
        return data, usage


class ClaudeExtractor:
    name = "claude"

    def __init__(self, client: ClaudeClient) -> None:
        self._c = client

    def extract(self, chunk: Chunk) -> tuple[ExtractionResult, Usage]:
        # Quotes must match the text exactly, so it isn't escaped; only its own end tag is defused.
        text = chunk.text.replace("</document", "< /document")
        user = f"<document title={quoteattr(chunk.title)} chunk={quoteattr(chunk.id)}>\n{text}\n</document>"
        data, usage = self._c.structured(prompts.EXTRACTION_SYSTEM, user, EXTRACTION_SCHEMA)
        try:
            return ExtractionResult.model_validate(data), usage
        except ValidationError as exc:
            raise ModelError(f"extraction output failed validation: {exc.errors()[:2]}") from exc


class ClaudeLLM:
    name = "claude"

    def __init__(self, client: ClaudeClient) -> None:
        self._c = client

    def plan(self, question: str) -> tuple[QueryPlan, Usage]:
        data, usage = self._c.structured(prompts.PLAN_SYSTEM, f"<question>{question}</question>",
                                         prompts.PLAN_SCHEMA, effort="low")
        try:
            return QueryPlan.model_validate(data), usage
        except ValidationError as exc:
            raise ModelError(f"plan failed validation: {exc.errors()[:2]}") from exc

    def _answer(self, question: str, evidence: str) -> tuple[Draft, Usage]:
        user = f"<question>{question}</question>\n<evidence>\n{evidence}\n</evidence>"
        data, usage = self._c.structured(prompts.ANSWER_SYSTEM, user, prompts.ANSWER_SCHEMA)
        return Draft(abstain=bool(data.get("abstain")), text=str(data.get("answer", "")),
                     entity_names=[str(x) for x in data.get("entities", [])],
                     cited=[str(x) for x in data.get("cited", [])]), usage

    def answer_from_chunks(self, question: str, plan: QueryPlan, chunks: list[Chunk],
                           lexicon: Lexicon) -> tuple[Draft, Usage]:
        evidence = "\n".join(f"<chunk id={quoteattr(c.id)} title={quoteattr(c.title)}>"
                             f"{html.escape(c.text, quote=False)}</chunk>" for c in chunks)
        return self._answer(question, evidence)

    def answer_from_paths(self, question: str, plan: QueryPlan, paths: list[GraphPath],
                          answers: list[Node]) -> tuple[Draft, Usage]:
        lines = []
        for p in paths:
            when = "; ".join(f"{e.relation} {e.valid_from or '?'}..{e.valid_to or 'now'}" for e in p.edges)
            lines.append(f'<path id="{p.id}">{p.render()} ({when})</path>')
        lines.append("<template_answers>" + ", ".join(n.name for n in answers) + "</template_answers>")
        return self._answer(question, "\n".join(lines))

    def summarize_community(self, community_id: int, nodes: list[Node],
                            edges: list[Edge]) -> tuple[CommunitySummary, Usage]:
        names = {n.id: n.name for n in nodes}
        facts = "\n".join(f"{names[e.source]} {e.relation} {names[e.target]}" for e in edges)
        user = "Entities: " + ", ".join(f"{n.name} ({n.type})" for n in nodes) + f"\nRelations:\n{facts}"
        data, usage = self._c.structured(prompts.SUMMARY_SYSTEM, user, prompts.SUMMARY_SCHEMA, effort="low")
        return CommunitySummary(id=community_id, title=str(data.get("title", "")),
                                summary=str(data.get("summary", "")), member_ids=[n.id for n in nodes],
                                key_entities=[str(x) for x in data.get("key_entities", [])]), usage

    def answer_global(self, question: str, plan: QueryPlan, summaries: list[CommunitySummary],
                      lexicon: Lexicon) -> tuple[Draft, Usage]:
        evidence = "\n".join(f'<community id="community:{s.id}" title="{s.title}">{s.summary}</community>'
                             for s in summaries)
        return self._answer(question, evidence)
