from __future__ import annotations

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from gkg.adapters.memory_graph import NetworkXGraphStore
from gkg.api import create_app
from gkg.container import build_container
from tests import files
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


def test_upload_ask_list_and_delete(client: TestClient) -> None:
    pdf = files.pdf("Welcome.", "Ana Silva leads the Legal Department.")
    r = client.post("/v1/documents/upload", files={"file": ("legal.pdf", pdf)})
    assert r.status_code == 201, r.text
    body = r.json()
    assert body["status"] == "created" and body["entities_and_facts"] == {"entities": 2, "facts": 1}
    again = client.post("/v1/documents/upload", files={"file": ("legal.pdf", pdf)}).json()
    assert again["status"] == "unchanged"
    answer = client.post("/v1/ask", json={"question": "Who leads the Legal Department?"}).json()["answer"]
    assert answer["entity_ids"] == ["ana-silva"] and answer["citations"][0]["location"] == "page 2"
    listed = {d["id"]: d for d in client.get("/v1/documents").json()}
    assert len(listed) == 48 and listed["legal.pdf"]["version"] == 1 and "content_hash" not in listed["legal.pdf"]
    assert client.delete("/v1/documents/legal.pdf").status_code == 200
    after = client.post("/v1/ask", json={"question": "Who leads the Legal Department?"}).json()
    assert after["answer"]["abstained"]


def test_upload_errors(client: TestClient) -> None:
    def send(name: str, data: bytes, **form: str) -> tuple[int, str]:
        r = client.post("/v1/documents/upload", files={"file": (name, data)}, data=form)
        return r.status_code, r.text

    assert send("a.exe", b"MZ")[0] == 415
    assert send("a.pdf", b"broken")[0] == 422
    assert "no text" in send("scan.pdf", files.pdf(""))[1]
    assert send("a.txt", b"x", doc_id="../a")[0] == 422
    assert send("a b.txt", b"one")[0] == 201 and send("a-b.txt", b"two")[0] == 409
    assert client.post("/v1/documents/upload", files={"file": ("a.txt", b"x")},
                       headers={"X-API-Key": "wrong"}).status_code == 401
    bad = {"documents": [{"id": "a#1", "title": "t", "text": "x"}]}
    assert client.post("/v1/documents", json=bad).status_code == 422  # "#" separates chunk numbers


def test_upload_size_limit() -> None:
    settings = make_settings(max_upload_mb=1)
    with TestClient(create_app(settings, build_container(settings, graph=NetworkXGraphStore()))) as tc:
        big = tc.post("/v1/documents/upload", files={"file": ("a.txt", b"x" * (1024 * 1024 + 1))})
        assert big.status_code == 413
