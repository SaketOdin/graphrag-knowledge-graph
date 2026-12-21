# Architecture

## Components (hexagonal)

```mermaid
flowchart LR
    subgraph Ports
      GS[GraphStore]
      VI[VectorIndex]
      CS[ChunkStore]
      EX[Extractor]
      LLM[ReasoningLLM]
    end
    subgraph Adapters
      NX[NetworkXGraphStore<br/>in-memory MultiDiGraph]
      N4[Neo4jGraphStore<br/>official driver, parameterised Cypher]
      HV[HybridVectorIndex<br/>hashing embeddings + BM25, RRF]
      CE[ClaudeExtractor<br/>structured outputs]
      FE[FixtureExtractor<br/>offline replay]
      RE[RuleBasedExtractor<br/>baseline]
      CL[ClaudeLLM]
      SL[ScriptedLLM<br/>offline fake]
    end
    NX --> GS
    N4 --> GS
    HV --> VI
    CE --> EX
    FE --> EX
    RE --> EX
    CL --> LLM
    SL --> LLM
    C[container.py<br/>composition root] -.wires.-> Ports
    API[FastAPI api.py] --> C
    CLI[cli.py] --> C
    EVAL[evals/run_eval.py] --> C
```

`gkg/container.py` is the only module that chooses adapters, based on `GKG_`-prefixed settings
(`gkg/config.py`).

## Ingestion

```mermaid
sequenceDiagram
    participant D as Document
    participant P as IngestionService
    participant X as Extractor (Claude / fixture / rules)
    participant R as EntityResolver
    participant G as GraphStore
    participant V as VectorIndex
    D->>P: ingest(docs)
    P->>P: sha256(title+text); skip if unchanged
    alt changed document
        P->>G: remove_provenance(doc_id)  (drop its assertions, prune orphans)
        P->>V: delete_doc(doc_id)
    end
    P->>P: chunk (paragraph packing, ~120 words)
    P->>V: upsert(chunks)
    loop each chunk
        P->>X: extract(chunk) -> entities, relations (schema enums)
        loop entities (full names first)
            P->>R: resolve(mention, type, aliases, doc_people)
            R-->>P: existing node(s) + rule, or "new"
            P->>G: put_node (merged aliases, + chunk provenance)
        end
        loop relations
            P->>P: endpoints known? schema-valid triple? evidence quote in chunk? not a self-loop?
            P->>G: put_edge (assertion = chunk_id, evidence, valid_from, valid_to)
        end
    end
    P->>P: version += 1 (invalidates lexicon + community cache)
```

### Provenance and time

Every node keeps the `chunk_ids` that mentioned it. Every edge keeps one **assertion** per chunk
that stated it: `(chunk_id, evidence quote, valid_from, valid_to)`, stored as parallel lists, because
Neo4j properties can't hold lists of maps. The validity interval is derived from the remaining
assertions (earliest stated start, latest stated end). So:

- removing a document removes exactly its assertions, and the interval is recomputed from what is left;
- "Payments Team owned LedgerCore from 2022-01" (team page) and "...until April 2025" (the
  announcement) combine into one edge `[2022-01, 2025-04)` with two citations.

## Query

```mermaid
flowchart TD
    Q[Question] --> PL[Planner: Claude structured output<br/>or scripted fake]
    PL --> VAL{validate_plan<br/>closed template set, schema enums,<br/>hop compatibility, depth cap}
    VAL -->|rejected| AB[Abstain + metric]
    VAL -->|ok| MODE{mode}
    MODE -->|vector| VR[hybrid retrieval top-k] --> RD[reader] --> A1[answer + chunk citations]
    MODE -->|graph / hybrid| LK[entity linking via Lexicon]
    LK --> T{template}
    T -->|path / history / latest_version| EXE[TemplateExecutor over GraphStore port]
    T -->|global| COM[Louvain communities -> cached summaries -> map-reduce]
    T -->|attribute| NOG[no graph answer]
    EXE --> P{paths found?}
    P -->|yes| CMP[compose from paths] --> A2[answer + path citations<br/>+ edge provenance chunks]
    P -->|no, graph mode| AB2[Abstain]
    P -->|no, hybrid| FB[reader over anchor provenance chunks + vector hits]
    NOG -->|graph mode| AB2
    NOG -->|hybrid| FB
    FB --> A3[answer + chunk citations]
```

- **Templates** (`gkg/query/templates.py`): `path` (1-3 hops, optional transitive closure up to depth
  4, current edges by default or `as_of` a month), `history` (predecessor `before` an entity, or the
  state `as_of` a month), `latest_version` (walk `SUPERSEDES` to the newest policy). Each has a
  display-only Cypher equivalent.
- **Hybrid**: template answers are authoritative when they exist; vector chunks add supporting
  citations. When the graph has nothing (value questions, empty traversals), the reader runs over the
  linked entity's provenance chunks plus vector hits.

## Claude usage

`gkg/llm/claude.py`: `client.beta.messages.create` with `model="claude-opus-5-5"`,
`thinking={"type": "adaptive"}`, explicit `output_config.effort` (`medium` for extraction and
answers, `low` for planning and community summaries), `output_config.format` JSON schemas (no
tools, so no forced `tool_choice`), `betas=["server-side-fallback-2026-07-01"]`,
`fallbacks="default"`, and a `cache_control` system prompt. `stop_reason` is checked before content
is read: `refusal` raises `ModelRefusal`; `max_tokens` / `model_context_window_exceeded` raise
`ModelTruncated`; `pause_turn` is unexpected without server tools and raises. Calls are single-turn,
so there is no tool loop to replay thinking blocks into. The client is `Anthropic()` with no
arguments. Tests never build a real client: a fixture makes that fail loudly, and the adapter is
tested against real SDK response types (`BetaMessage`).

## Neo4j model

```
(:Entity:Person {id, name, type, aliases[], chunk_ids[]})
-[:REPORTS_TO {chunk_ids[], evidence[], froms[], tos[]}]->
(:Entity:Person ...)
```

A unique constraint on `Entity.id` is created at start-up. All values are query parameters; labels
and relationship types come only from the schema allowlist. The integration suite
(`tests/test_graph_store_contract.py`, `tests/test_integration_neo4j.py`) runs the same contract
against networkx and Neo4j, and checks that Neo4j ends up with exactly the same nodes and edges as
the in-memory build.

## Observability

structlog (JSON in prod) and Prometheus at `/metrics`: `gkg_questions_total{mode,template,outcome}`,
`gkg_question_seconds`, `gkg_extraction_calls_total`, `gkg_dropped_relations_total{reason}`,
`gkg_plan_rejections_total{reason}`, `gkg_graph_writes_total`, and HTTP metrics.

## Known limitations

- The document-hash registry is in memory. After a restart against Neo4j, re-ingesting is safe
  (provenance is replaced, not duplicated) but every document is re-extracted.
- Chunks and the vector index are in memory. A production deployment would put them in pgvector
  (as in the sibling repos) or in Neo4j's vector index.
- Each hop of a template is one `edges_of` round trip. That's fine at this scale; for large graphs,
  push the whole template down as one Cypher query.
- One interval per (source, relation, target): someone who leaves a team and later rejoins it can't
  be represented.
