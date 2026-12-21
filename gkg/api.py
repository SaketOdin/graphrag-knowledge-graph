"""FastAPI app: ingest, ask, graph explore (subgraphs), communities, health and metrics."""
# NOTE: no "from __future__ import annotations" here: FastAPI resolves the local Annotated aliases at runtime.


import hmac
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

from gkg.config import Settings
from gkg.container import Container, build_container
from gkg.domain import Answer, Document, GraphPath, Node
from gkg.observability import HTTP_LATENCY, HTTP_REQUESTS, configure_logging
from gkg.query.templates import cypher_for

STATIC = Path(__file__).parent / "static"


class IngestRequest(BaseModel):
    documents: list[Document] = Field(min_length=1, max_length=200)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    mode: Literal["vector", "graph", "hybrid"] = "hybrid"


class AskResponse(BaseModel):
    answer: Answer
    cypher: str
    cost_usd: float


class SubgraphResponse(BaseModel):
    center: str
    nodes: list[Node]
    edges: list[GraphPath]


def create_app(settings: Settings, container: Container | None = None) -> FastAPI:
    configure_logging(settings.env)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        c = container or build_container(settings)
        if settings.load_corpus_on_startup:
            c.load_bundled_corpus()
        app.state.c = c
        yield
        c.close()

    app = FastAPI(title="graphrag-knowledge-graph", version="0.1.0", lifespan=lifespan)

    @app.middleware("http")
    async def metrics_mw(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        t0 = time.perf_counter()
        resp = await call_next(request)
        route = request.scope.get("route")
        path = getattr(route, "path", "unmatched")
        HTTP_REQUESTS.labels(route=path, method=request.method, status=str(resp.status_code)).inc()
        HTTP_LATENCY.labels(route=path).observe(time.perf_counter() - t0)
        return resp

    def c_dep(request: Request) -> Container:
        return request.app.state.c

    def auth(x_api_key: Annotated[str | None, Header()] = None) -> None:
        expected = settings.api_key.get_secret_value()
        if expected and not (x_api_key and hmac.compare_digest(x_api_key, expected)):
            raise HTTPException(401, "missing or invalid X-API-Key")

    C = Annotated[Container, Depends(c_dep)]

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz")
    def readyz(c: C) -> dict[str, Any]:
        return {"status": "ready", "nodes": len(c.graph.nodes()), "docs": len(c.ingestion.doc_hashes)}

    @app.get("/metrics")
    def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.post("/v1/documents", dependencies=[Depends(auth)])
    def ingest(body: IngestRequest, c: C) -> dict[str, object]:
        return c.ingestion.ingest(body.documents).as_dict()

    @app.delete("/v1/documents/{doc_id}", dependencies=[Depends(auth)])
    def delete_doc(doc_id: str, c: C) -> dict[str, bool]:
        if not c.ingestion.delete(doc_id):
            raise HTTPException(404, "unknown document")
        return {"deleted": True}

    @app.post("/v1/ask", dependencies=[Depends(auth)])
    def ask(body: AskRequest, c: C) -> AskResponse:
        ans = c.engine.ask(body.question, body.mode)
        return AskResponse(answer=ans, cypher=cypher_for(ans.plan) if ans.plan else "",
                           cost_usd=c.cost_usd(ans.usage))

    @app.get("/v1/graph/entities", dependencies=[Depends(auth)])
    def entities(c: C, q: str = "", type: str | None = None, limit: int = Query(50, le=500)) -> list[Node]:
        out = [n for n in c.graph.nodes() if (not type or n.type == type)
               and (not q or q.lower() in (n.name + " " + " ".join(n.aliases)).lower())]
        return sorted(out, key=lambda n: n.name)[:limit]

    @app.get("/v1/graph/subgraph", dependencies=[Depends(auth)])
    def subgraph(c: C, entity: str, depth: int = Query(1, ge=1, le=3)) -> SubgraphResponse:
        node = c.graph.get_node(entity) or c.engine.lexicon().link(entity)
        if node is None:
            raise HTTPException(404, "unknown entity")
        nodes, edges = c.engine.subgraph(node.id, depth)
        return SubgraphResponse(center=node.id, nodes=nodes, edges=edges)

    @app.get("/v1/graph/communities", dependencies=[Depends(auth)])
    def communities(c: C) -> list[dict[str, Any]]:
        return [s.model_dump() for s in c.communities.summaries(c.ingestion.version)]

    @app.get("/", include_in_schema=False)
    def ui() -> FileResponse:
        return FileResponse(STATIC / "graph.html")

    return app
