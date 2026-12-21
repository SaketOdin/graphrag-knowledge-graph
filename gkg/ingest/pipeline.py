"""Ingestion: chunk -> extract (schema-validated) -> resolve -> merge into the graph, with
provenance on every node and edge, and incremental re-ingestion by content hash."""

from __future__ import annotations

import hashlib
import threading
from collections import Counter
from dataclasses import dataclass, field

import structlog

from gkg.domain import Chunk, Document, Edge, ExtractionResult, Node, Usage
from gkg.ingest.merge import merge_edge, merge_node, repoint
from gkg.ingest.resolution import Decision, EntityResolver
from gkg.names import slug
from gkg.observability import DROPPED_RELATIONS, EXTRACTION_CALLS, GRAPH_WRITES
from gkg.ports import ChunkStore, Extractor, GraphStore, VectorIndex
from gkg.schema import is_valid_triple
from gkg.text import chunk_document

log = structlog.get_logger(__name__)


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

    def as_dict(self) -> dict[str, object]:
        return {
            "docs_processed": self.docs_processed, "docs_skipped": self.docs_skipped,
            "docs_replaced": self.docs_replaced, "chunks": self.chunks,
            "extraction_calls": self.extraction_calls, "nodes_created": self.nodes_created,
            "nodes_merged": self.nodes_merged, "edges_written": self.edges_written,
            "dropped_relations": dict(self.dropped), "resolution_rules": dict(self.rules),
            "usage": self.usage.model_dump(),
        }


class IngestionService:
    def __init__(self, graph: GraphStore, chunks: ChunkStore, index: VectorIndex, extractor: Extractor,
                 resolver: EntityResolver | None = None, chunk_words: int = 120) -> None:
        self.graph = graph
        self.chunks = chunks
        self.index = index
        self.extractor = extractor
        self.resolver = resolver or EntityResolver()
        self.chunk_words = chunk_words
        self.doc_hashes: dict[str, str] = {}
        self.resolution_log: list[ResolutionRecord] = []
        self.version = 0  # bumped on every graph change (community cache key)
        self._lock = threading.Lock()
        self._loaded = False

    # ------------------------------------------------------------------ public API
    def ingest(self, docs: list[Document]) -> IngestReport:
        report = IngestReport()
        with self._lock:
            if not self._loaded:
                self.resolver.load(self.graph.nodes())
                self._loaded = True
            for doc in docs:
                digest = hashlib.sha256(f"{doc.title}\n{doc.text}".encode()).hexdigest()
                previous = self.doc_hashes.get(doc.id)
                if previous == digest:
                    report.docs_skipped += 1
                    continue
                if previous is not None:
                    self._remove(doc.id)
                    report.docs_replaced += 1
                self._ingest_doc(doc, report)
                self.doc_hashes[doc.id] = digest
                report.docs_processed += 1
            if report.docs_processed:
                self.version += 1
        log.info("ingest_done", **{k: v for k, v in report.as_dict().items() if k != "usage"})
        return report

    def delete(self, doc_id: str) -> bool:
        with self._lock:
            if doc_id not in self.doc_hashes:
                return False
            self._remove(doc_id)
            del self.doc_hashes[doc_id]
            self.version += 1
            return True

    # ------------------------------------------------------------------ internals
    def _remove(self, doc_id: str) -> None:
        self.graph.remove_provenance(doc_id)
        self.chunks.delete_doc(doc_id)
        self.index.delete_doc(doc_id)
        self.resolution_log = [r for r in self.resolution_log if r.doc_id != doc_id]
        self.resolver.load(self.graph.nodes())

    def _ingest_doc(self, doc: Document, report: IngestReport) -> None:
        chunks = chunk_document(doc, self.chunk_words)
        self.chunks.put(chunks)
        self.index.upsert(chunks)
        report.chunks += len(chunks)
        doc_people: set[str] = set()
        for chunk in chunks:
            result, usage = self.extractor.extract(chunk)
            EXTRACTION_CALLS.labels(extractor=self.extractor.name).inc()
            report.extraction_calls += 1
            report.usage.add(usage)
            self._apply(chunk, result, doc_people, report)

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
