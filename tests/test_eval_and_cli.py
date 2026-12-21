from __future__ import annotations

import json
from pathlib import Path

import pytest

from evals import run_eval
from gkg import cli


def test_offline_eval_gate_passes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "offline.json"
    assert run_eval.main(["--out", str(out)]) == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert set(report["qa"]) == {"vector", "graph", "hybrid"}
    # graph-only cannot answer value questions; hybrid falls back to text for them
    assert report["qa"]["graph"]["single_hop"]["accuracy"] < report["qa"]["hybrid"]["single_hop"]["accuracy"]
    assert "Quality gate passed" in capsys.readouterr().out


def test_cli_ask_all_modes(capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GKG_LLM_PROVIDER", "fake")
    monkeypatch.setenv("GKG_EXTRACTOR", "fixture")
    monkeypatch.setenv("GKG_GRAPH_BACKEND", "memory")
    assert cli.main(["ask", "Which team owned Notify before the Mobile Team?", "--mode", "all"]) == 0
    out = capsys.readouterr().out
    assert "[graph] Identity Team" in out and "cypher:" in out


def test_cli_explore(capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GKG_GRAPH_BACKEND", "memory")
    monkeypatch.setenv("GKG_LLM_PROVIDER", "fake")
    monkeypatch.setenv("GKG_EXTRACTOR", "fixture")
    assert cli.main(["explore", "LedgerCore"]) == 0
    assert "OWNS" in capsys.readouterr().out
