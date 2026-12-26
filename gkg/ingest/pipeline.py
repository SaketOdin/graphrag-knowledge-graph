"""Ingestion: chunk -> extract (schema-validated) -> resolve -> merge into the graph, with
provenance on every node and edge, and incremental re-ingestion by content hash.

A document is read, extracted and embedded first. Only then is it written, in one transaction
that replaces its old version, so a failure or a crash leaves the previous version in place.
Several processes can share a store: they take turns writing, and each notices from the stored
version when it has to load what another one changed."""

from __future__ import annotations

import hashlib
import json
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import structlog

from gkg.domain import Chunk, Document, DocumentInfo, Edge, ExtractionResult, Node, Usage
from gkg.ingest.merge import merge_edge, merge_node, repoint
from gkg.ingest.resolution import Decision, EntityResolver
from gkg.names import slug
from gkg.observability import DOCUMENTS, DROPPED_RELATIONS, EXTRACTION_CALLS, GRAPH_WRITES
from gkg.ports import ChunkStore, Extractor, GraphStore, VectorIndex
from gkg.schema import is_valid_triple
from gkg.text import chunk_document

log = structlog.get_logger(__name__)


class ExtractionFailed(RuntimeError):
    """The extractor (usually a model call) failed; trying again later may work."""


@dataclass
class ResolutionRecord:
    doc_id: str
    mention: str
    type: str
    node_id: str
    rule: str


@dataclass
class IngestReport:
    docs_processed: int = 0
    docs_skipped: int = 0
    docs_replaced: int = 0
    chunks: int = 0
    extraction_calls: int = 0
    nodes_created: int = 0
    nodes_merged: int = 0
    edges_written: int = 0
    dropped: Counter[str] = field(default_factory=Counter)
    rules: Counter[str] = field(default_factory=Counter)
    usage: Usage = field(default_factory=Usage)
    documents: list[tuple[DocumentInfo, str]] = field(default_factory=list)  # with its status
    failed: dict[str, str] = field(default_factory=dict)  # document id -> reason

    def as_dict(self) -> dict[str, object]:
        return {
            "docs_processed": self.docs_processed, "docs_skipped": self.docs_skipped,
            "docs_replaced": self.docs_replaced, "chunks": self.chunks,
            "extraction_calls": self.extraction_calls, "nodes_created": self.nodes_created,
            "nodes_merged": self.nodes_merged, "edges_written": self.edges_written,
            "dropped_relations": dict(self.dropped), "resolution_rules": dict(self.rules),
            "usage": self.usage.model_dump(),
            "documents": [d.model_dump(mode="json") | {"status": status} for d, status in self.documents],
            "failed": self.failed,
        }


class IngestionService:
    def __init__(self, graph: GraphStore, chunks: ChunkStore, index: VectorIndex, extractor: Extractor,
                 resolver: EntityResolver | None = None, chunk_words: int = 120,
                 workers: int = 4, max_chunks: int = 500) -> None:
        self.graph = graph
        self.chunks = chunks
        self.index = index
        self.extractor = extractor
        self.resolver = resolver or EntityResolver()
        self.chunk_words = chunk_words
        self.workers, self.max_chunks = workers, max_chunks
        self.documents: dict[str, DocumentInfo] = {}
        self.resolution_log: list[ResolutionRecord] = []
        self.version = -1  # the stored version this process has loaded; -1: load before use
        self._lock = threading.Lock()
        self.refresh()

    # ------------------------------------------------------------------ public API
    def refresh(self) -> int:
        """Load what another process changed, if anything. Returns the version in use."""
        # While this process is writing, questions go on with what is loaded.
        if self._lock.acquire(blocking=False):
            try:
                if self.graph.version() != self.version:
                    self._load()
            finally:
                self._lock.release()
        return self.version

    def ingest(self, docs: list[Document]) -> IngestReport:
        """One document that fails doesn't stop the others; see ``failed`` in the report."""
        report = IngestReport()
        for doc in docs:
            try:
                info, status = self.ingest_one(doc, report)
            except (ValueError, ExtractionFailed) as exc:
                DOCUMENTS.labels(status="failed").inc()
                report.failed[doc.id] = str(exc)
            else:
                report.documents.append((info, status))
        log.info("ingest_done", **{k: v for k, v in report.as_dict().items() if k not in ("usage", "documents")})
        return report

    def ingest_one(self, doc: Document, report: IngestReport | None = None) -> tuple[DocumentInfo, str]:
        """Returns the stored document and "created", "updated" or "unchanged"."""
        report = report if report is not None else IngestReport()
        digest = self._digest(doc)
        current = self.graph.get_document(doc.id)
        if current and current.content_hash == digest:
            return self._unchanged(current, report)
        chunks = chunk_document(doc, self.chunk_words)
        if not chunks:
            raise ValueError("no text found")
        if len(chunks) > self.max_chunks:
            raise ValueError(f"the document has {len(chunks)} passages; the limit is {self.max_chunks}")
        extracted = self._extract(chunks, report)
        vectors = self.index.embed(chunks)

        with self._lock:
            log_before = list(self.resolution_log)
            try:
                with self.graph.transaction():
                    version = self.graph.bump_version()
                    if version != self.version + 1:
                        self._load()
                    current = self.graph.get_document(doc.id)
                    if current and current.content_hash == digest:  # another process was faster
                        self.version = version
                        return self._unchanged(current, report)
                    self._forget(doc.id)
                    doc_people: set[str] = set()
                    for chunk, result in zip(chunks, extracted, strict=True):
                        self._apply(chunk, result, doc_people, report)
                    info = DocumentInfo(
                        id=doc.id, title=doc.title, source=doc.source, content_hash=digest,
                        embedder=self.index.embedder_name, chunks=len(chunks),
                        version=current.version + 1 if current else 1)
                    self.graph.put_document(info, chunks, vectors)
            except BaseException:
                self.version = -1  # nothing was stored; load again before the next use
                self.resolution_log = log_before
                raise
            self.chunks.delete_doc(doc.id)
            self.chunks.put(chunks)
            self.index.delete_doc(doc.id)
            self.index.put(chunks, vectors)
            self.documents[doc.id] = info
            self.version = version
        status = "updated" if current else "created"
        DOCUMENTS.labels(status=status).inc()
        report.docs_processed += 1
        report.docs_replaced += current is not None
        report.chunks += len(chunks)
        return info, status

    def delete(self, doc_id: str) -> bool:
        with self._lock:
            if self.graph.get_document(doc_id) is None:
                return False
            try:
                with self.graph.transaction():
                    version = self.graph.bump_version()
                    if version != self.version + 1:
                        self._load()
                    self._forget(doc_id)
                    self.graph.delete_document(doc_id)
            except BaseException:
                self.version = -1
                raise
            self.chunks.delete_doc(doc_id)
            self.index.delete_doc(doc_id)
            self.documents.pop(doc_id, None)
            self.version = version
            return True

    # ------------------------------------------------------------------ internals
    def _digest(self, doc: Document) -> str:
        """Covers the extractor too: switching from the offline rules to Claude reads the
        documents again the next time they are sent."""
        parts = [doc.title, doc.text, doc.date, [[s.text, s.location] for s in doc.sections],
                 self.extractor.name, self.chunk_words]
        return hashlib.sha256(json.dumps(parts).encode()).hexdigest()

    @staticmethod
    def _unchanged(info: DocumentInfo, report: IngestReport) -> tuple[DocumentInfo, str]:
        DOCUMENTS.labels(status="unchanged").inc()
        report.docs_skipped += 1
        return info, "unchanged"

    def _load(self) -> None:
        version = self.graph.version()  # first: a change after this line loads again next time
        self.documents = {d.id: d for d in self.graph.documents()}
        rows = self.graph.stored_chunks()
        chunks = [c for c, _ in rows]
        vectors = [v for _, v in rows]
        stale = [i for i, c in enumerate(chunks)
                 if c.doc_id not in self.documents
                 or self.documents[c.doc_id].embedder != self.index.embedder_name]
        if stale:  # the embedding model was changed: old vectors can't be compared with new ones
            log.warning("embedding_again", chunks=len(stale), model=self.index.embedder_name)
            for i, vector in zip(stale, self.index.embed([chunks[i] for i in stale]), strict=True):
                vectors[i] = vector
        self.chunks.replace_all(chunks)
        self.index.replace_all(chunks, vectors)
        self.resolver.load(self.graph.nodes())
        self.version = version

    def _extract(self, chunks: list[Chunk], report: IngestReport) -> list[ExtractionResult]:
        """A model call per chunk, a few at a time."""
        pool = ThreadPoolExecutor(max_workers=self.workers)
        try:
            results = []
            for result, usage in pool.map(self.extractor.extract, chunks):
                EXTRACTION_CALLS.labels(extractor=self.extractor.name).inc()
                report.extraction_calls += 1
                report.usage.add(usage)
                results.append(result)
            return results
        except Exception as exc:
            log.exception("extraction_failed", doc_id=chunks[0].doc_id)
            raise ExtractionFailed(f"extraction failed ({type(exc).__name__})") from exc
        finally:
            pool.shutdown(wait=True, cancel_futures=True)

    def _forget(self, doc_id: str) -> None:
        self.graph.remove_provenance(doc_id)
        self.resolution_log = [r for r in self.resolution_log if r.doc_id != doc_id]
        self.resolver.load(self.graph.nodes())

    def _new_id(self, name: str, etype: str) -> str:
        base = slug(name)
        if self.graph.get_node(base) is None:
            return base
        candidate = f"{base}-{etype.lower()}"
        n = 2
        while self.graph.get_node(candidate) is not None:
            candidate = f"{base}-{etype.lower()}-{n}"
            n += 1
        return candidate

    def _merge_nodes(self, keep: str, drop: str) -> None:
        """An alias bridged two nodes: fold ``drop`` into ``keep`` and re-point its edges."""
        a, b = self.graph.get_node(keep), self.graph.get_node(drop)
        if a is None or b is None or keep == drop:
            return
        self.graph.put_node(merge_node(a, b))
        for direction in ("out", "in"):
            for e in self.graph.edges_of(drop, direction):
                moved = repoint(e, drop, keep)
                self.graph.delete_edge(e.source, e.relation, e.target)
                if moved.source == moved.target:
                    continue
                existing = self.graph.get_edge(*moved.key)
                self.graph.put_edge(merge_edge(existing, moved) if existing else moved)
        self.graph.delete_node(drop)
        self.resolver.remove(drop)
        merged = self.graph.get_node(keep)
        if merged:
            self.resolver.add(merged)
        for r in self.resolution_log:
            if r.node_id == drop:
                r.node_id = keep

    def _resolve_entity(self, chunk: Chunk, name: str, etype: str, aliases: list[str],
                        doc_people: set[str], report: IngestReport) -> str:
        decisions: list[Decision] = self.resolver.resolve(name, etype, aliases, doc_people)
        if len([d for d in decisions if d.rule == "first_name_in_doc"]) > 1:
            decisions = []  # ambiguous bare first name: do not guess
        incoming = Node(id="", name=name, type=etype, aliases=aliases, chunk_ids=[chunk.id])  # type: ignore[arg-type]
        if not decisions:
            node = incoming.model_copy(update={"id": self._new_id(name, etype)})
            self.graph.put_node(node)
            self.resolver.add(node)
            report.nodes_created += 1
            rule = "new"
            node_id = node.id
        else:
            node_id = decisions[0].node_id or ""
            for extra in decisions[1:]:
                if extra.node_id and extra.node_id != node_id:
                    self._merge_nodes(node_id, extra.node_id)
                    report.nodes_merged += 1
            existing = self.graph.get_node(node_id)
            assert existing is not None
            # Prefer the fuller form as display name ("Project Atlas" over "Atlas").
            prefer = decisions[0].rule in {"core_match", "initial_surname", "nickname_prefix",
                                           "first_name_in_doc"} and len(name) > len(existing.name) \
                and not name[len(existing.name):].islower()
            node = merge_node(existing, incoming.model_copy(update={"id": node_id}), prefer)
            self.graph.put_node(node)
            self.resolver.add(node)
            rule = decisions[0].rule
        report.rules[rule] += 1
        if etype == "Person":
            doc_people.add(node_id)
        self.resolution_log.append(ResolutionRecord(chunk.doc_id, name, etype, node_id, rule))
        return node_id

    def _apply(self, chunk: Chunk, result: ExtractionResult, doc_people: set[str], report: IngestReport) -> None:
        local: dict[str, str] = {}
        # Full names first, so a bare first name can attach to a person already in this doc.
        for ent in sorted(result.entities, key=lambda e: -len(e.name.split())):
            nid = self._resolve_entity(chunk, ent.name, ent.type, ent.aliases, doc_people, report)
            local[ent.name] = nid
            for a in ent.aliases:
                local.setdefault(a, nid)
        flat = " ".join(chunk.text.split())
        for rel in result.relations:
            src, dst = local.get(rel.source), local.get(rel.target)
            if src is None or dst is None:
                self._drop(report, "unknown_endpoint")
                continue
            # Endpoints may have been merged away while resolving later entities.
            src_node, dst_node = self.graph.get_node(src), self.graph.get_node(dst)
            if src_node is None or dst_node is None:
                src_node = src_node or self._find_by_alias(rel.source)
                dst_node = dst_node or self._find_by_alias(rel.target)
            if src_node is None or dst_node is None:
                self._drop(report, "unknown_endpoint")
                continue
            if src_node.id == dst_node.id:
                self._drop(report, "self_loop")
                continue
            if not is_valid_triple(src_node.type, rel.relation, dst_node.type):
                self._drop(report, "schema_violation")
                continue
            if not rel.evidence or " ".join(rel.evidence.split()) not in flat:
                self._drop(report, "evidence_not_in_chunk")
                continue
            edge = Edge.asserted(src_node.id, rel.relation, dst_node.id, chunk.id, rel.evidence,
                                 rel.valid_from, rel.valid_to)
            existing = self.graph.get_edge(*edge.key)
            self.graph.put_edge(merge_edge(existing, edge) if existing else edge)
            GRAPH_WRITES.labels(kind="edge").inc()
            report.edges_written += 1

    def _find_by_alias(self, mention: str) -> Node | None:
        for r in reversed(self.resolution_log):
            if r.mention == mention:
                return self.graph.get_node(r.node_id)
        return None

    @staticmethod
    def _drop(report: IngestReport, reason: str) -> None:
        report.dropped[reason] += 1
        DROPPED_RELATIONS.labels(reason=reason).inc()
