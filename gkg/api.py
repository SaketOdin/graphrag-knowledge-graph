"""FastAPI app: ingest, upload, list and delete documents, ask, graph explore (subgraphs),
communities, health and metrics."""
# NOTE: no "from __future__ import annotations" here: FastAPI resolves the local Annotated aliases at runtime.


import hmac
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, Literal

import structlog
from fastapi import (
    Depends,
    FastAPI,
    File,
    Form,
    Header,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
)
from fastapi.responses import FileResponse, JSONResponse
from neo4j.exceptions import DriverError, Neo4jError
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

from gkg.config import Settings
from gkg.container import Container, build_container
from gkg.domain import Answer, Document, DocumentInfo, GraphPath, Node
from gkg.ingest.files import document_id, read_document
from gkg.ingest.parsers import UnsupportedFileType
from gkg.ingest.pipeline import ExtractionFailed, IngestReport
from gkg.llm.claude import ModelError
from gkg.observability import HTTP_LATENCY, HTTP_REQUESTS, configure_logging
from gkg.query.templates import cypher_for

log = structlog.get_logger(__name__)
STATIC = Path(__file__).parent / "static"


class IngestRequest(BaseModel):
    documents: list[Document] = Field(min_length=1, max_length=200)


class UploadResponse(BaseModel):
    document: DocumentInfo
    status: Literal["created", "updated", "unchanged"]
    entities_and_facts: dict[str, int]  # what the extractor found in this version
    warning: str | None = None  # e.g. pages without readable text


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
            c.load_corpus_if_empty()
        app.state.c = c
        yield
        c.close()

    app = FastAPI(title="graphrag-knowledge-graph", version="0.2.0", lifespan=lifespan)

    @app.exception_handler(DriverError)
    @app.exception_handler(Neo4jError)
    async def store_down(_: Request, exc: Exception) -> JSONResponse:
        log.error("graph_store_error", error=repr(exc))
        return JSONResponse({"detail": "the graph store is not available"}, status_code=503)

    @app.exception_handler(ModelError)
    async def model_failed(_: Request, exc: Exception) -> JSONResponse:
        log.error("model_error", error=repr(exc))
        return JSONResponse({"detail": f"the model gave no usable answer ({type(exc).__name__})"}, status_code=502)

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
        return {"status": "ready", "nodes": len(c.engine.lexicon()), "docs": len(c.ingestion.documents)}

    @app.get("/metrics")
    def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.post("/v1/documents", dependencies=[Depends(auth)])
    def ingest(body: IngestRequest, c: C, response: Response) -> dict[str, object]:
        report = c.ingestion.ingest(body.documents)
        if report.failed and not report.documents:
            response.status_code = 422
        return report.as_dict()

    @app.get("/v1/documents", dependencies=[Depends(auth)])
    def list_docs(c: C) -> list[DocumentInfo]:
        return c.graph.documents()

    @app.post("/v1/documents/upload", dependencies=[Depends(auth)], status_code=201)
    def upload(
        c: C,
        file: Annotated[UploadFile, File()],
        doc_id: Annotated[str | None, Form(pattern=r"^[A-Za-z0-9._\-]{1,200}$")] = None,
        title: Annotated[str | None, Form(max_length=300)] = None,
    ) -> UploadResponse:
        """The same filename adds a new version of the same document; ``doc_id`` picks one yourself."""
        name = file.filename or ""
        data = file.file.read(settings.max_upload_mb * 1024 * 1024 + 1)
        if len(data) > settings.max_upload_mb * 1024 * 1024:
            raise HTTPException(413, f"the file is larger than {settings.max_upload_mb} MB")
        if doc_id is None and (current := c.graph.get_document(document_id(name))) and current.source != name:
            raise HTTPException(409, f"document {current.id!r} came from {current.source or 'text'!r}. "
                                     "Send doc_id to replace it or to pick another id.")
        report = IngestReport()
        try:
            doc, warning = read_document(name, data, doc_id)
            if title and title.strip():
                doc.title = title.strip()
            info, status = c.ingestion.ingest_one(doc, report)
        except UnsupportedFileType as exc:
            raise HTTPException(415, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except ExtractionFailed as exc:
            raise HTTPException(502, str(exc)) from exc
        return UploadResponse(document=info, status=status, warning=warning,  # type: ignore[arg-type]
                              entities_and_facts={"entities": sum(report.rules.values()),
                                                  "facts": report.edges_written})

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
        return [s.model_dump() for s in c.communities.summaries(c.ingestion.refresh())]

    @app.get("/", include_in_schema=False)
    def ui() -> FileResponse:
        return FileResponse(STATIC / "graph.html")

    return app
