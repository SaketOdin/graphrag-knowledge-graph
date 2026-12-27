"""Domain models shared by every layer. No I/O here."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, Field, computed_field

from gkg.schema import Direction, EntityType, RelationType

Month = str  # "YYYY-MM"


class TextSection(BaseModel):
    text: str
    location: str = ""  # where in the file, e.g. "page 3"; shown in citations


class Document(BaseModel):
    id: str = Field(min_length=1, max_length=200, pattern=r"^[^#/\\\x00]+$")  # "#" separates the chunk number
    title: str
    text: str
    date: str | None = None
    source: str = ""  # filename, for uploads
    sections: list[TextSection] = Field(default_factory=list)  # empty: chunk ``text`` as a whole


class DocumentInfo(BaseModel):
    """What is stored about a document besides its chunks and its part of the graph."""

    id: str
    title: str
    source: str = ""
    content_hash: str = Field(default="", exclude=True)
    embedder: str = Field(default="", exclude=True)  # which model made the stored vectors
    version: int = 1
    chunks: int = 0
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class Chunk(BaseModel):
    id: str  # "<doc_id>#<n>"
    doc_id: str
    index: int
    text: str
    title: str = ""
    location: str = ""


# ---------------------------------------------------------------- extraction output (per chunk)
class ExtractedEntity(BaseModel):
    name: str
    type: EntityType
    aliases: list[str] = Field(default_factory=list)


class ExtractedRelation(BaseModel):
    source: str
    relation: RelationType
    target: str
    valid_from: Month | None = None
    valid_to: Month | None = None
    evidence: str = ""


class ExtractionResult(BaseModel):
    entities: list[ExtractedEntity] = Field(default_factory=list)
    relations: list[ExtractedRelation] = Field(default_factory=list)


# ---------------------------------------------------------------- graph
class Node(BaseModel):
    id: str
    name: str
    type: EntityType
    aliases: list[str] = Field(default_factory=list)
    chunk_ids: list[str] = Field(default_factory=list)  # provenance

    @property
    def doc_ids(self) -> list[str]:
        return sorted({c.split("#", 1)[0] for c in self.chunk_ids})


class Edge(BaseModel):
    """A relationship plus every assertion of it. Assertions are parallel lists (one entry per
    chunk that stated the fact) so a document can be removed exactly; the validity interval is
    derived from what the remaining assertions say."""

    source: str
    relation: RelationType
    target: str
    chunk_ids: list[str] = Field(default_factory=list)
    evidence: list[str] = Field(default_factory=list)
    froms: list[str] = Field(default_factory=list)  # "" = start not stated
    tos: list[str] = Field(default_factory=list)  # "" = end not stated

    @classmethod
    def asserted(cls, source: str, relation: str, target: str, chunk_id: str, evidence: str = "",
                 valid_from: str | None = None, valid_to: str | None = None) -> Edge:
        return cls(source=source, relation=relation, target=target,  # type: ignore[arg-type]
                   chunk_ids=[chunk_id], evidence=[evidence],
                   froms=[valid_from or ""], tos=[valid_to or ""])

    @computed_field  # type: ignore[prop-decorator]
    @property
    def valid_from(self) -> Month | None:
        vals = [f for f in self.froms if f]
        return min(vals) if vals else None

    @computed_field  # type: ignore[prop-decorator]
    @property
    def valid_to(self) -> Month | None:
        """A stated end wins over 'no end mentioned': a document saying the relationship ended
        is information; an older one that does not mention an end is not."""
        vals = [t for t in self.tos if t]
        return max(vals) if vals else None

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.source, self.relation, self.target)

    @property
    def doc_ids(self) -> list[str]:
        return sorted({c.split("#", 1)[0] for c in self.chunk_ids})

    def assertions(self) -> list[tuple[str, str, str, str]]:
        return list(zip(self.chunk_ids, self.evidence, self.froms, self.tos, strict=True))

    def with_assertions(self, rows: list[tuple[str, str, str, str]]) -> Edge:
        return Edge(source=self.source, relation=self.relation, target=self.target,
                    chunk_ids=[r[0] for r in rows], evidence=[r[1] for r in rows],
                    froms=[r[2] for r in rows], tos=[r[3] for r in rows])

    def without_doc(self, doc_id: str) -> Edge | None:
        rows = [r for r in self.assertions() if not r[0].startswith(doc_id + "#")]
        return self.with_assertions(rows) if rows else None

    def current(self) -> bool:
        return self.valid_to is None

    def active_at(self, month: Month) -> bool:
        """Known to hold at ``month``. An unknown start counts as 'before anything we know'."""
        if self.valid_to is not None and month >= self.valid_to:
            return False
        return self.valid_from is None or self.valid_from <= month


class Subgraph(BaseModel):
    nodes: list[Node]
    edges: list[Edge]


# ---------------------------------------------------------------- query
Template = Literal["path", "history", "latest_version", "attribute", "global"]
AnswerType = Literal["Person", "Organization", "Product", "Project", "Policy", "Event",
                     "Attribute", "Count", "Summary"]


class Hop(BaseModel):
    relation: RelationType
    direction: Direction
    transitive: bool = False


class QueryPlan(BaseModel):
    """What the planner (Claude or the scripted fake) returns. Validated before execution;
    never contains query-language text."""

    template: Template
    anchor: str | None = None  # entity mention to link
    hops: list[Hop] = Field(default_factory=list, max_length=3)
    target_type: EntityType | None = None
    aggregate: Literal["list", "count"] = "list"
    before: str | None = None  # history: the entity whose predecessor we want
    as_of: Month | None = Field(default=None, pattern=r"^\d{4}-\d{2}$")
    keywords: list[str] = Field(default_factory=list, max_length=8)
    answer_type: AnswerType = "Summary"


class PathEdge(BaseModel):
    source: str
    source_name: str
    relation: str
    target: str
    target_name: str
    valid_from: Month | None = None
    valid_to: Month | None = None
    chunk_ids: list[str] = Field(default_factory=list)


class GraphPath(BaseModel):
    id: str
    edges: list[PathEdge]
    start: str = ""  # node the traversal started from (the linked anchor)

    def render(self) -> str:
        if not self.edges:
            return ""
        first = self.edges[0]
        node = self.start or first.source
        parts = [first.source_name if node == first.source else first.target_name]
        for e in self.edges:
            if e.source == node:
                parts += [f"-[{e.relation}]->", e.target_name]
                node = e.target
            else:
                parts += [f"<-[{e.relation}]-", e.source_name]
                node = e.source
        return " ".join(parts)


class Citation(BaseModel):
    chunk_id: str
    doc_id: str
    quote: str = ""
    location: str = ""


class Usage(BaseModel):
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    estimated: bool = True  # True when tokens are word-count estimates (offline fake)

    def add(self, other: Usage) -> None:
        self.llm_calls += other.llm_calls
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.cache_read_tokens += other.cache_read_tokens
        self.estimated = self.estimated and other.estimated


class Draft(BaseModel):
    """An answer as produced by a reader/composer, before the engine attaches provenance."""

    abstain: bool = False
    text: str = ""
    entity_names: list[str] = Field(default_factory=list)
    cited: list[str] = Field(default_factory=list)  # chunk ids or path ids


Mode = Literal["vector", "graph", "hybrid"]


class Answer(BaseModel):
    question: str
    mode: Mode
    abstained: bool
    text: str
    entity_ids: list[str] = Field(default_factory=list)
    entity_names: list[str] = Field(default_factory=list)
    count: int | None = None
    citations: list[Citation] = Field(default_factory=list)
    paths: list[GraphPath] = Field(default_factory=list)
    plan: QueryPlan | None = None
    linked: dict[str, str] = Field(default_factory=dict)  # mention -> node id
    usage: Usage = Field(default_factory=Usage)
    latency_ms: float = 0.0
    notes: list[str] = Field(default_factory=list)


class CommunitySummary(BaseModel):
    id: int
    title: str
    summary: str
    member_ids: list[str]
    key_entities: list[str] = Field(default_factory=list)
