from __future__ import annotations

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from gkg.adapters.memory_graph import NetworkXGraphStore
from gkg.api import create_app
from gkg.container import build_container
from tests.conftest import make_settings

KEY = "-".join(["test", "key"])  # built at runtime; not a real secret


@pytest.fixture
def client() -> Iterator[TestClient]:
    settings = make_settings(load_corpus_on_startup=True, api_key=KEY)
    app = create_app(settings, build_container(settings, graph=NetworkXGraphStore()))
    with TestClient(app) as tc:
        tc.headers["X-API-Key"] = KEY
        yield tc


def test_health_ready_metrics(client: TestClient) -> None:
    assert client.get("/healthz").json() == {"status": "ok"}
    assert client.get("/readyz").json()["docs"] == 47
    assert "gkg_extraction_calls_total" in client.get("/metrics").text


def test_auth_required(client: TestClient) -> None:
    r = client.post("/v1/ask", json={"question": "Who owns AuthHub?"}, headers={"X-API-Key": "wrong"})
    assert r.status_code == 401


def test_ask_returns_paths_and_cypher(client: TestClient) -> None:
    r = client.post("/v1/ask", json={"question": "Who leads the team that owns AuthHub?", "mode": "graph"})
    body = r.json()
    assert r.status_code == 200
    assert body["answer"]["entity_ids"] == ["aisha-khan"]
    assert body["answer"]["paths"][0]["edges"][0]["relation"] == "OWNS"
    assert "$anchor" in body["cypher"]


def test_subgraph_entities_and_communities(client: TestClient) -> None:
    sub = client.get("/v1/graph/subgraph", params={"entity": "Notify", "depth": 1}).json()
    assert sub["center"] == "notify" and len(sub["nodes"]) >= 4
    assert client.get("/v1/graph/subgraph", params={"entity": "Zephyr"}).status_code == 404
    ents = client.get("/v1/graph/entities", params={"type": "Policy"}).json()
    assert all(e["type"] == "Policy" for e in ents) and len(ents) == 11
    assert len(client.get("/v1/graph/communities").json()) >= 2


def test_ingest_and_delete_document(client: TestClient) -> None:
    doc = {"id": "org-099-legal", "title": "Legal", "text": "Ana Silva leads the Legal Department."}
    r = client.post("/v1/documents", json={"documents": [doc]})
    assert r.status_code == 200 and r.json()["docs_processed"] == 1
    assert client.delete("/v1/documents/org-099-legal").json() == {"deleted": True}
    assert client.delete("/v1/documents/org-099-legal").status_code == 404


def test_ui_served(client: TestClient) -> None:
    assert "cytoscape" in client.get("/").text
