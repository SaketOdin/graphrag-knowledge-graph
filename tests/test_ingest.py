from __future__ import annotations

from gkg.container import Container
from gkg.domain import Chunk, Document, ExtractedEntity, ExtractedRelation, ExtractionResult, Usage
from gkg.extraction.fixture import RuleBasedExtractor
from gkg.text import load_corpus
from tests.conftest import ROOT


def test_every_node_and_edge_has_provenance(loaded: Container) -> None:
    chunk_ids = {c.id for c in loaded.chunks.all()}
    assert loaded.graph.nodes() and loaded.graph.edges()
    for n in loaded.graph.nodes():
        assert n.chunk_ids and set(n.chunk_ids) <= chunk_ids, n.id
    for e in loaded.graph.edges():
        assert e.chunk_ids and set(e.chunk_ids) <= chunk_ids, e.key
        for cid, ev in zip(e.chunk_ids, e.evidence, strict=True):
            chunk = loaded.chunks.get(cid)
            assert chunk is not None and " ".join(ev.split()) in " ".join(chunk.text.split())


def test_resolution_merges_aliases(loaded: Container) -> None:
    priya = loaded.graph.get_node("priya-raman")
    assert priya is not None and {"Priya", "P. Raman"} <= set(priya.aliases)
    pay = loaded.graph.get_node("halcyon-pay")
    assert pay is not None and "HPay" in pay.aliases  # bridged across the glossary and the product page
    assert loaded.graph.get_node("hpay") is None
    assert loaded.graph.get_node("mark-bellamy") is not None and loaded.graph.get_node("marcus-bell") is not None


def test_temporal_facts_merge_across_documents(loaded: Container) -> None:
    old = loaded.graph.get_edge("payments-team", "OWNS", "ledgercore")
    new = loaded.graph.get_edge("core-ledger-team", "OWNS", "ledgercore")
    assert old is not None and (old.valid_from, old.valid_to) == ("2022-01", "2025-04")
    assert new is not None and (new.valid_from, new.valid_to) == ("2025-04", None)
    assert len(old.doc_ids) == 2  # stated in the team page and in the announcement


def test_incremental_reingest(fresh: Container) -> None:
    docs = load_corpus(ROOT / "data" / "corpus")
    first = fresh.ingestion.ingest(docs)
    assert first.docs_processed == len(docs)
    again = fresh.ingestion.ingest(docs)
    assert again.docs_processed == 0 and again.extraction_calls == 0 and again.docs_skipped == len(docs)

    # Edit one doc: Notify no longer depends on SignalPost; only that doc is re-extracted.
    target = next(d for d in docs if d.id == "prod-007-notify")
    edited = target.model_copy(update={"text": target.text.replace(
        "Notify depends on SignalPost, an external SMS provider, for text-message delivery.",
        "Notify now sends SMS through its own gateway.")})
    before = fresh.graph.get_edge("notify", "DEPENDS_ON", "signalpost")
    assert before is not None and len(before.doc_ids) == 2
    report = fresh.ingestion.ingest([edited])
    assert report.docs_replaced == 1 and report.extraction_calls == 1
    after = fresh.graph.get_edge("notify", "DEPENDS_ON", "signalpost")
    assert after is not None and after.doc_ids == ["prod-008-vendor-directory"]  # other source remains

    assert fresh.ingestion.delete("prod-008-vendor-directory")
    assert fresh.graph.get_edge("notify", "DEPENDS_ON", "signalpost") is None


class _Scripted:
    name = "scripted"

    def __init__(self, result: ExtractionResult) -> None:
        self.result = result

    def extract(self, chunk: Chunk) -> tuple[ExtractionResult, Usage]:
        return self.result, Usage(llm_calls=1)


def _rel(src: str, rel: str, dst: str, evidence: str = "Ana Silva owns Orion") -> ExtractedRelation:
    return ExtractedRelation(source=src, relation=rel, target=dst, evidence=evidence)  # type: ignore[arg-type]


def test_invalid_extractions_are_dropped(fresh: Container) -> None:
    fresh.ingestion.extractor = _Scripted(ExtractionResult(
        entities=[ExtractedEntity(name="Ana Silva", type="Person"), ExtractedEntity(name="Orion", type="Product")],
        relations=[
            _rel("Orion", "REPORTS_TO", "Ana Silva"),
            _rel("Ana Silva", "OWNS", "Orion", "a quote that is not there"),
            _rel("Ana Silva", "OWNS", "Ghost"),
            _rel("Ana Silva", "OWNS", "Orion"),
        ],
    ))
    report = fresh.ingestion.ingest([Document(id="x", title="x", text="Ana Silva owns Orion.")])
    assert report.dropped == {"schema_violation": 1, "evidence_not_in_chunk": 1, "unknown_endpoint": 1}
    assert report.edges_written == 1


def test_rule_based_extractor_finds_simple_facts() -> None:
    chunk = Chunk(id="d#0", doc_id="d", index=0,
                  text="Aisha Khan leads the Identity Team. The Identity Team owns AuthHub.")
    result, usage = RuleBasedExtractor().extract(chunk)
    triples = {(r.source, r.relation, r.target) for r in result.relations}
    assert ("Aisha Khan", "LEADS", "Identity Team") in triples
    assert ("Identity Team", "OWNS", "AuthHub") in triples
    assert usage.llm_calls == 0
