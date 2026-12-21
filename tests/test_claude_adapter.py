"""The Claude adapter against a recording stand-in that returns real SDK response types."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest
from anthropic.types.beta import BetaMessage

from gkg.domain import Chunk
from gkg.llm.claude import ClaudeClient, ClaudeExtractor, ClaudeLLM, ModelError, ModelRefusal, ModelTruncated


def msg(payload: dict[str, Any] | str, stop_reason: str = "end_turn") -> BetaMessage:
    text = payload if isinstance(payload, str) else json.dumps(payload)
    return BetaMessage.model_validate({
        "id": "msg_test", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
        "content": [{"type": "thinking", "thinking": "", "signature": "sig"}, {"type": "text", "text": text}],
        "stop_reason": stop_reason, "stop_sequence": None,
        "usage": {"input_tokens": 100, "output_tokens": 20, "cache_read_input_tokens": 900,
                  "cache_creation_input_tokens": 0},
    })


class FakeAnthropic:
    def __init__(self, responses: list[BetaMessage]) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kw: Any) -> BetaMessage:
        self.calls.append(kw)
        return self.responses.pop(0)


CHUNK = Chunk(id="d#0", doc_id="d", index=0, text="Aisha Khan leads the Identity Team.", title="t")


def test_request_follows_conventions() -> None:
    fake = FakeAnthropic([msg({"entities": [{"name": "Aisha Khan", "type": "Person", "aliases": []}],
                               "relations": []})])
    result, usage = ClaudeExtractor(ClaudeClient(client=fake, effort="high")).extract(CHUNK)
    assert result.entities[0].name == "Aisha Khan"
    assert usage.cache_read_tokens == 900 and not usage.estimated
    kw = fake.calls[0]
    assert kw["model"] == "claude-opus-5-5"
    assert kw["thinking"] == {"type": "adaptive"}
    assert kw["output_config"]["effort"] == "high"
    assert kw["output_config"]["format"]["type"] == "json_schema"
    assert kw["betas"] == ["server-side-fallback-2026-07-01"] and kw["fallbacks"] == "default"
    assert kw["system"][0]["cache_control"] == {"type": "ephemeral"}
    for banned in ("temperature", "top_p", "top_k", "tool_choice"):
        assert banned not in kw
    assert "budget_tokens" not in json.dumps(kw["thinking"])
    assert kw["messages"][-1]["role"] == "user"  # no assistant prefill


@pytest.mark.parametrize(("stop", "exc"), [("refusal", ModelRefusal), ("max_tokens", ModelTruncated),
                                           ("model_context_window_exceeded", ModelTruncated),
                                           ("pause_turn", ModelError)])
def test_stop_reason_checked_before_content(stop: str, exc: type[Exception]) -> None:
    fake = FakeAnthropic([msg({"entities": [], "relations": []}, stop_reason=stop)])
    with pytest.raises(exc):
        ClaudeExtractor(ClaudeClient(client=fake)).extract(CHUNK)


def test_invalid_json_and_invalid_schema_raise() -> None:
    with pytest.raises(ModelError):
        ClaudeExtractor(ClaudeClient(client=FakeAnthropic([msg("not json")]))).extract(CHUNK)
    bad = msg({"entities": [{"name": "X", "type": "Spaceship", "aliases": []}], "relations": []})
    with pytest.raises(ModelError):
        ClaudeExtractor(ClaudeClient(client=FakeAnthropic([bad]))).extract(CHUNK)


def test_plan_and_answer() -> None:
    plan = {"template": "path", "anchor": "AuthHub", "hops": [{"relation": "OWNS", "direction": "in",
            "transitive": False}], "target_type": "Organization", "aggregate": "list", "before": None,
            "as_of": None, "keywords": [], "answer_type": "Organization"}
    answer = {"abstain": False, "answer": "Identity Team", "entities": ["Identity Team"], "cited": ["p1"]}
    fake = FakeAnthropic([msg(plan), msg(answer)])
    llm = ClaudeLLM(ClaudeClient(client=fake))
    p, _ = llm.plan("Who owns AuthHub?")
    assert p.hops[0].relation == "OWNS"
    assert fake.calls[0]["output_config"]["effort"] == "low"
    d, _ = llm.answer_from_paths("Who owns AuthHub?", p, [], [])
    assert d.entity_names == ["Identity Team"] and d.cited == ["p1"]


def test_container_wires_claude_without_network(monkeypatch: pytest.MonkeyPatch) -> None:
    import anthropic

    from gkg.container import build_container
    from tests.conftest import make_settings

    monkeypatch.setattr(anthropic, "Anthropic", lambda: FakeAnthropic([]))
    c = build_container(make_settings(llm_provider="claude", extractor="claude"))
    assert c.llm.name == "claude" and c.extractor.name == "claude"
