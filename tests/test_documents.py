"""Uploads, versions, failures and restarts, on both graph stores."""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator

import pytest

from gkg.adapters.memory_graph import NetworkXGraphStore
from gkg.container import Container, build_container
from gkg.domain import Chunk, Document, ExtractionResult, Usage
from gkg.extraction.fixture import RuleBasedExtractor
from gkg.ingest.files import document_id, load_folder, read_document
from gkg.ports import GraphStore
from gkg.text import chunk_document, parse_document
from tests import files
from tests.conftest import make_settings, neo4j_params

Start = Callable[[], Container]
ANA = "Ana Silva leads the Legal Department."
BEN = "Ben Ortiz leads the Legal Department."


@pytest.fixture(params=["memory", pytest.param("neo4j", marks=pytest.mark.neo4j)])
def start(request: pytest.FixtureRequest) -> Iterator[Start]:
    """Each call is a new process on the same stored graph."""
    stores: list[GraphStore] = []
    if request.param == "memory":
        shared = NetworkXGraphStore()

        def connect() -> GraphStore:
            return shared
    else:
        params = neo4j_params()
        if params is None:
            pytest.skip("GKG_TEST_NEO4J_URI not set")
        from gkg.adapters.neo4j_graph import Neo4jGraphStore

        def connect() -> GraphStore:
            store = Neo4jGraphStore(params["uri"], params["user"], params["password"])
            store.start()
            return store

        connect().clear()

    def new_process() -> Container:
        stores.append(connect())
        return build_container(make_settings(extractor="rules"), graph=stores[-1])

    yield new_process
    for s in stores:
        s.clear()
        s.close()


def _leaders(c: Container) -> set[str]:
    return {e.source for e in c.graph.edges() if e.relation == "LEADS"}


def _found(c: Container, query: str) -> list[str]:
    c.ingestion.refresh()
    return [chunk.text for chunk, _ in c.index.search(query, 3)]


def test_everything_survives_a_restart(start: Start) -> None:
    first = start()
    info, status = first.ingestion.ingest_one(Document(id="legal", title="Legal", text=ANA))
    assert (status, info.version) == ("created", 1)

    second = start()
    assert _found(second, "legal department") == [ANA]
    assert second.engine.ask("Who leads the Legal Department?", "graph").citations[0].chunk_id == "legal#0"
    assert second.ingestion.ingest_one(Document(id="legal", title="Legal", text=ANA))[1] == "unchanged"
    info, status = second.ingestion.ingest_one(Document(id="legal", title="Legal", text=BEN))
    assert (status, info.version) == ("updated", 2)
    assert _leaders(second) == {"ben-ortiz"} and second.graph.get_node("ana-silva") is None

    assert _found(first, "legal department") == [BEN]  # the other process notices
    assert first.engine.ask("Who leads the Legal Department?", "graph").entity_ids == ["ben-ortiz"]
    assert first.ingestion.delete("legal") and not second.ingestion.delete("legal")
    assert _found(second, "legal department") == [] and second.graph.nodes() == []


class _FailsOn(RuleBasedExtractor):
    def __init__(self, word: str) -> None:
        super().__init__()
        self.word = word

    def extract(self, chunk: Chunk) -> tuple[ExtractionResult, Usage]:
        if self.word in chunk.text:
            raise TimeoutError("model did not answer")
        return super().extract(chunk)


def test_failed_extraction_keeps_the_old_version_and_the_other_documents(start: Start) -> None:
    c = start()
    c.ingestion.ingest([Document(id="legal", title="Legal", text=ANA)])
    c.ingestion.extractor = _FailsOn("Ben")
    report = c.ingestion.ingest([Document(id="legal", title="Legal", text=BEN),
                                 Document(id="empty", title="Empty", text=" "),
                                 Document(id="ops", title="Ops", text="Cara Diaz leads the Billing Team.")])
    assert report.failed == {"legal": "extraction failed (TimeoutError)", "empty": "no text found"}
    assert [d.id for d, _ in report.documents] == ["ops"]
    assert _leaders(c) == {"ana-silva", "cara-diaz"} and ANA in _found(c, "legal department")


def test_crash_while_writing_changes_nothing(start: Start, monkeypatch: pytest.MonkeyPatch) -> None:
    c = start()
    c.ingestion.ingest_one(Document(id="legal", title="Legal", text=ANA))
    before = c.graph.version()

    def crash(*args: object) -> None:
        raise RuntimeError("crash")

    with monkeypatch.context() as m, pytest.raises(RuntimeError, match="crash"):
        m.setattr(c.graph, "put_document", crash)  # the last step, after the graph was changed
        c.ingestion.ingest_one(Document(id="legal", title="Legal", text=BEN))
    assert c.graph.version() == before and _leaders(c) == {"ana-silva"}
    assert _found(c, "legal department") == [ANA]
    assert c.ingestion.ingest_one(Document(id="legal", title="Legal", text=BEN))[1] == "updated"
    assert _leaders(c) == {"ben-ortiz"}


def test_two_processes_writing_at_once_share_one_entity(start: Start) -> None:
    """Both documents name the same new department. Without taking turns, each process would
    create its own node for it, or lose the other's changes."""
    a, b = start(), start()
    errors: list[BaseException] = []

    def work(c: Container, name: str) -> None:
        try:
            for i in range(4):
                c.ingestion.ingest_one(Document(id=f"{name}{i}", title=name, text=ANA))
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=work, args=pair) for pair in ((a, "a"), (b, "b"))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    fresh = start()
    assert {n.id for n in fresh.graph.nodes()} == {"ana-silva", "legal-department"}
    edge = fresh.graph.get_edge("ana-silva", "LEADS", "legal-department")
    assert edge and len(edge.doc_ids) == 8
    assert len(fresh.graph.documents()) == len(fresh.chunks.all()) == 8
    a.ingestion.refresh()
    assert len(a.chunks.all()) == 8


def test_new_embedding_model_is_used_for_stored_documents(start: Start) -> None:
    start().ingestion.ingest_one(Document(id="legal", title="Legal", text=ANA))
    c = start()
    other = build_container(make_settings(extractor="rules", embedding_dim=64), graph=c.graph)
    assert _found(other, "legal department") == [ANA]


def test_deleted_samples_stay_deleted() -> None:
    c = build_container(make_settings(), graph=NetworkXGraphStore())
    c.load_corpus_if_empty()
    assert c.ingestion.delete("prod-007-notify")
    c.load_corpus_if_empty()
    assert c.graph.get_document("prod-007-notify") is None


# ---------------------------------------------------------------- files and chunks
def test_files_become_documents_with_locations() -> None:
    doc, warning = read_document("Org chart.pdf", files.pdf("Welcome.", "", ANA))
    assert (doc.id, doc.title, doc.source) == ("Org-chart.pdf", "Org chart", "Org chart.pdf")
    assert [(c.text, c.location) for c in chunk_document(doc)] == [("Welcome.", "page 1"), (ANA, "page 3")]
    assert warning and "1 of 3 pages" in warning
    word, _ = read_document("a.docx", files.docx("Legal", ANA, [["Team", "Lead"], ["Ops", "Cara Diaz"]]))
    assert ANA in word.text and "Team: Ops; Lead: Cara Diaz." in word.text
    assert document_id("報告.pdf") != document_id("計画.pdf")


def test_folder_and_front_matter(tmp_path) -> None:  # type: ignore[no-untyped-def]
    (tmp_path / "a.md").write_text("---\ntitle: Alpha\ndate: 2025-01\n---\nText", encoding="utf-8")
    (tmp_path / "b.xlsx").write_bytes(files.xlsx("People", [["Name"], ["Ana"]]))
    (tmp_path / "c.zip").write_bytes(b"ignored")
    docs = load_folder(tmp_path)
    assert [(d.id, d.title, d.date) for d in docs] == [("a", "Alpha", "2025-01"), ("b.xlsx", "b", None)]
    assert parse_document("x", "--- not front matter").text == "--- not front matter"


def test_page_without_blank_lines_is_split_between_sentences() -> None:
    text = " ".join(f"Sentence number {i} has exactly eight words here." for i in range(100))
    chunks = chunk_document(Document(id="d", title="D", text=text))
    assert max(len(c.text.split()) for c in chunks) <= 120
    assert all(c.text.endswith("here.") for c in chunks)
    huge = chunk_document(Document(id="d", title="D", text="word " * 1000))
    assert max(len(c.text.split()) for c in huge) <= 120


def test_too_many_passages_are_refused_before_any_model_call() -> None:
    c = build_container(make_settings(extractor="rules", max_chunks_per_document=2), graph=NetworkXGraphStore())
    with pytest.raises(ValueError, match="limit is 2"):
        c.ingestion.ingest_one(Document(id="d", title="D", text="word " * 1000))
    assert c.ingestion.extractor.calls == 0  # type: ignore[attr-defined]


def test_reranker_order_and_failure() -> None:
    from gkg.adapters.vector import HashingEmbedder, HybridVectorIndex

    class Reversed:
        def score(self, query: str, texts: list[str]) -> list[float]:
            return [float(i) for i in range(len(texts))]

    class Broken:
        def score(self, query: str, texts: list[str]) -> list[float]:
            raise RuntimeError("no model")

    chunks = [Chunk(id=f"d#{i}", doc_id="d", index=i, text=f"legal {'team ' * i}") for i in range(5)]
    orders = []
    for reranker in (None, Reversed(), Broken()):
        index = HybridVectorIndex(HashingEmbedder(), reranker=reranker)
        index.put(chunks, index.embed(chunks))
        orders.append([c.id for c, _ in index.search("legal team", 5)])
    assert orders[1] == orders[0][::-1] and orders[2] == orders[0]


def test_a_model_that_cannot_be_loaded_is_not_blamed_on_the_document() -> None:
    from gkg.adapters.local_models import FastEmbedder

    class Offline(FastEmbedder):
        def _build(self) -> object:
            raise ValueError("Could not load model from any source")

    with pytest.raises(RuntimeError, match="could not be loaded"):
        Offline("some-model").embed(["text"])
