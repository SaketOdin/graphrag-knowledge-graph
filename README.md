# graphrag-knowledge-graph

Knowledge-graph RAG built to answer one question: **when does a knowledge graph beat vector search,
and when doesn't it?** Documents go through schema-first entity and relation extraction with Claude
structured outputs. Entities are resolved, and every node and edge links back to the chunks that
asserted it. The graph lives behind a store port with **networkx** and **Neo4j** adapters. Questions
are answered through validated query templates (never model-written Cypher), GraphRAG-style
community summaries, or a hybrid of graph paths and vector chunks. Then all three modes are compared
on the same 40 questions, including the ones where the graph loses.

![CI](https://github.com/SaketOdin/graphrag-knowledge-graph/actions/workflows/ci.yml/badge.svg)

## Contents

- [The problem](#the-problem)
- [The solution](#the-solution)
- [How this relates to my other RAG repos](#how-this-relates-to-my-other-rag-repos)
- [Architecture](#architecture)
- [High-level design](#high-level-design)
- [Low-level design](#low-level-design)
- [Design decisions](#design-decisions)
- [Quick start](#quick-start)
- [Results (offline, measured)](#results-offline-measured)
- [What's implemented](#whats-implemented)
- [Claude API usage](#claude-api-usage)
- [Project layout](#project-layout)
- [Configuration](#configuration)
- [Run in a dev container](#run-in-a-dev-container)
- [Limitations](#limitations)
- [Glossary](#glossary)
- [License](#license)

## The problem

Vector search finds passages that *sound like* the question. Some questions need facts that are spread over several documents:

- "Which team owns the product that Project X depends on?" No single passage says this.
- "Who led it before March?" needs time, not similarity.
- "How many projects does this policy govern?" needs counting, not the best few passages.

A knowledge graph can answer these, but it costs more to build and can be wrong in new ways. Most articles show only the wins. This project asks the practical question: **when is the graph worth it, and when is plain search better?**

## The solution

Build both, over the same documents, and compare them on the same 40 questions.

1. Documents are split, and Claude extracts entities and relations in a **fixed schema**, each with a quote as proof.
2. Names that mean the same thing are joined ("Payments Team" and "Payments").
3. Facts are stored in a graph with their dates and the passage they came from.
4. A question is answered in one of three modes: `vector`, `graph` or `hybrid`.
5. An evaluation reports accuracy by question type, **including where the graph loses**.

For graph questions the model only picks a template and fills in values. It never writes a database query.

## How this relates to my other RAG repos

[`enterprise-rag-platform`](https://github.com/SaketOdin/enterprise-rag-platform) is a fixed
retrieve-rerank-generate pipeline, and
[`agentic-rag-assistant`](https://github.com/SaketOdin/agentic-rag-assistant) is an agent that
plans its own vector, web and API tool calls. Both retrieve **chunks**. This repo adds a typed,
resolved, time-aware **graph** next to the chunks and measures the trade-off. The vector baseline
here uses the same retrieval recipe as those repos (dense + BM25 fused with RRF), so the comparison
isn't against a strawman retriever.

## Architecture

```mermaid
flowchart LR
    D[Documents] --> CH[Chunker] --> X[Claude extraction<br/>typed schema, evidence quotes]
    X --> V{schema-valid?<br/>quote in chunk?}
    V -->|no| DROP[dropped + counted]
    V -->|yes| R[Entity resolution<br/>rules + similarity + version guard]
    R --> G[(Graph store<br/>networkx / Neo4j<br/>provenance on every edge)]
    CH --> VI[(Vector index<br/>dense + BM25, RRF)]
    Q[Question] --> P[Planner -> QueryPlan<br/>closed template set]
    P --> VAL{validate}
    VAL --> L[Entity linking] --> T[Templates: path / history / latest_version]
    T --> G
    VAL --> GL[Global: Louvain communities<br/>-> cached summaries]
    GL --> G
    Q --> VI
    T --> H[Hybrid: graph paths + vector chunks]
    VI --> H
    H --> A[Answer + path and chunk citations]
```

## High-level design

### Main parts

| Part | What it is responsible for | Code |
|---|---|---|
| **Documents** | PDF, Word, Excel, PowerPoint and more. | [`read_document`](gkg/ingest/files.py) |
| **Ingestion** | Splits text, finds facts and adds them to the graph. | [`IngestionService`](gkg/ingest/pipeline.py) |
| **Extractor** | Claude returns things and links in a fixed shape. | [`ClaudeExtractor`](gkg/llm/claude.py) |
| **Name matching** | Decides whether two names mean the same thing. | [`EntityResolver`](gkg/ingest/resolution.py) |
| **Graph store** | Keeps the map, the documents and their passages. | [`Neo4jGraphStore`](gkg/adapters/neo4j_graph.py) |
| **Query engine** | Runs text, graph or combined mode. | [`QueryEngine`](gkg/query/engine.py) |
| **Plan checker** | Refuses any plan that is not on the allowed list. | [`validate_plan`](gkg/query/planner.py) |
| **Text search** | Finds passages without the graph. | [`HybridVectorIndex`](gkg/adapters/vector.py) |
| **API or CLI** | Takes the question and returns answer and sources. | [`create_app`](gkg/api.py) |

### Layers

| Layer | Purpose | Where |
|---|---|---|
| Entry points | Web service and command line | [`api.py`](gkg/api.py) [`main.py`](gkg/main.py) [`cli.py`](gkg/cli.py) [`static`](gkg/static) |
| Building the graph | Reading files, matching and merging | [`ingest`](gkg/ingest) [`extraction`](gkg/extraction) [`schema.py`](gkg/schema.py) [`names.py`](gkg/names.py) [`text.py`](gkg/text.py) |
| Answering | Plans, templates and summaries | [`gkg/query`](gkg/query) |
| Model adapters | Claude and an offline stand-in | [`gkg/llm`](gkg/llm) |
| Storage | Graph and text search | [`gkg/adapters`](gkg/adapters) |
| Shared basics | Data shapes, settings and wiring | [`domain.py`](gkg/domain.py) [`ports.py`](gkg/ports.py) [`config.py`](gkg/config.py) [`container.py`](gkg/container.py) [`observability.py`](gkg/observability.py) |
| Evaluation and setup | The comparison, and a start-up helper | [`evals`](evals), [`.devcontainer`](.devcontainer) |

### Tech stack

| Technology | Used for |
|---|---|
| Python + FastAPI | The web service |
| Claude | Pulls facts out of text and plans how to answer |
| Neo4j | A database made for graphs. It also keeps the documents and passages |
| networkx | The same graph in memory, for tests and demos |
| BM25 + embeddings | Text search to compare with |
| fastembed | Optional small local models for search and re-ranking |

## Low-level design

### Step by step: adding a document

1. A file is uploaded and its text is read. [`read_document`](gkg/ingest/files.py)
2. A fingerprint shows if the file is unchanged, and then it is skipped. [`IngestionService._unchanged`](gkg/ingest/pipeline.py)
3. The text is split into passages. [`chunk_document`](gkg/text.py)
4. Claude lists things and links, each with a quote from the text. [`ClaudeExtractor.extract`](gkg/llm/claude.py)
5. A link that the schema does not allow is thrown away. [`is_valid_triple`](gkg/schema.py)
6. Each name is compared with names already in the graph. [`EntityResolver.resolve`](gkg/ingest/resolution.py)
7. New facts are merged, keeping their source passage. [`merge_edge`](gkg/ingest/merge.py)
8. For a changed document, the old facts are removed in the same step. [`IngestionService._forget`](gkg/ingest/pipeline.py)
9. Everything is saved together, or nothing is. [`Neo4jGraphStore.transaction`](gkg/adapters/neo4j_graph.py)
10. Other copies of the service notice the change before they answer. [`IngestionService.refresh`](gkg/ingest/pipeline.py)

### Step by step: answering with the graph

1. Claude suggests a plan: a template name and some values. [`ClaudeLLM.plan`](gkg/llm/claude.py)
2. The plan is checked against the allowed templates. [`validate_plan`](gkg/query/planner.py)
3. Names in the question are matched to things in the graph. [`Lexicon.link`](gkg/query/lexicon.py)
4. The template follows the links. [`TemplateExecutor.path`](gkg/query/templates.py)
5. Claude writes the answer from the paths found. [`ClaudeLLM.answer_from_paths`](gkg/llm/claude.py)
6. Sources are attached before it is returned. [`QueryEngine.ask`](gkg/query/engine.py)

### Graph schema

Six entity types: Person, Organization, Product, Project, Policy, Event. Ten relation types, each with allowed ends:

| Relation | From | To | Dated |
|---|---|---|---|
| `WORKS_FOR` | Person | Organization | yes |
| `REPORTS_TO` | Person | Person | yes |
| `LEADS` | Person | Organization, Project | yes |
| `OWNS` | Organization, Person | Product, Policy, Project | yes |
| `PART_OF` | Organization | Organization | yes |
| `DEPENDS_ON` | Product, Project | Product, Project, Organization | no |
| `DELIVERS` | Project | Product | no |
| `GOVERNS` | Policy | Product, Project, Organization | no |
| `SUPERSEDES` | Policy | Policy | yes |
| `AFFECTED` | Event | Organization, Product, Project | yes |

A relation whose ends do not fit is thrown away. Every edge keeps the chunk ids, quotes and dates of each statement that supports it.

### Matching names

`EntityResolver.resolve()` tries the strict rules first and stops at the first level that matches:

1. Exact name or known alias.
2. Same core name, an acronym, or a name plus a descriptor. People have their own rules.
3. Letter-pattern similarity of at least 0.88. For people the last name must match too.

"API v1" and "API v2" are never joined, because the version numbers differ. If a name matches two existing nodes, those nodes are merged.

### From question to answer

```mermaid
flowchart LR
    Q[Question] --> P[Claude picks a template]
    P --> V{validate_plan}
    V -->|allowed| L[Match names to nodes] --> T[Run prepared template] --> A[Answer + sources]
    V -->|refused| F[No answer: 'I could not form a safe query']
```

Templates: `path`, `history`, `latest_version`, `attribute`, `global`. The checker refuses a path with more than 3 hops, hops whose types do not connect, a target that cannot be reached, and a history question with no date.

### Updating a document

Reading and extraction happen first, outside any transaction. Then the old facts are removed and the new ones added in **one transaction**. If the model or the parser fails, the old version stays complete. A fact also stated by another document survives.

### HTTP API

`POST /v1/ask` · `POST /v1/documents` · `POST /v1/documents/upload` · `GET /v1/documents` · `DELETE /v1/documents/{id}` · `GET /v1/graph/entities` · `GET /v1/graph/subgraph` · `GET /v1/graph/communities` · `/healthz` `/readyz` `/metrics`

## Design decisions

| Decision | Why | ADR |
|---|---|---|
| Schema-first extraction with enum-constrained structured outputs and evidence quotes checked against the chunk | A queryable vocabulary; invented edges are dropped and counted | [0001](docs/adr/0001-schema-first-extraction.md) |
| Ordered resolution rules + trigram similarity + version guard + alias bridging | Merges "P. Raman"/"Priya"; never merges DRP v2/v3 or "Mark Bellamy"/"Marcus Bell" | [0002](docs/adr/0002-entity-resolution.md) |
| Model picks a template and typed parameters; no LLM-written Cypher; labels/types allowlisted | Safe, testable, fails loudly; equivalent Cypher is shown | [0003](docs/adr/0003-safe-query-generation.md) |
| Local path search plus global Louvain community summaries | Top-k chunks don't give coverage for global questions | [0004](docs/adr/0004-global-vs-local-search.md) |
| Graph as an addition to vector, hybrid by default | The measurements show value lookups and weak extraction favour vector | [0005](docs/adr/0005-when-not-to-use-a-graph.md) |
| Per-chunk assertions on edges (parallel lists) | Exact incremental deletes; intervals recomputed from the remaining evidence | [ARCHITECTURE](docs/ARCHITECTURE.md) |

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest -q                                               # no network, no API calls
python -m evals.run_eval                                # offline evaluation + CI quality gate
python -m evals.run_eval --extractor rules              # extraction ablation

gkg ask "Which teams depend on LedgerCore, directly or indirectly?" --mode all
gkg ask "Who led Project Atlas before Marcus Bell?" --mode graph
gkg explore "Notify" --depth 2
gkg communities
```

Example (offline, from the run above):

```
[vector] Fraud Analytics Team
[graph] Fraud Analytics Team, Mobile Team, Payments Team
    path p1: LedgerCore <-[DEPENDS_ON]- Sentinel <-[OWNS]- Fraud Analytics Team
    path p2: LedgerCore <-[DEPENDS_ON]- Halcyon Pay <-[DEPENDS_ON]- Halcyon Wallet <-[OWNS]- Mobile Team
    path p3: LedgerCore <-[DEPENDS_ON]- Halcyon Pay <-[OWNS]- Payments Team
    cypher: MATCH (a:Entity {id: $anchor}) MATCH (a)<-[:DEPENDS_ON*1..4]-(n1) MATCH (n1)<-[:OWNS]-(n2:Organization) RETURN DISTINCT n2
```

With Neo4j and the API (`docker compose up --build`, then open http://localhost:8000 for the small
Cytoscape explorer):

```bash
curl -s localhost:8000/v1/ask -H 'Content-Type: application/json' \
     -d '{"question":"Who leads the team that owns AuthHub?","mode":"graph"}'
curl -s 'localhost:8000/v1/graph/subgraph?entity=LedgerCore&depth=2'
curl -s localhost:8000/v1/documents -H 'Content-Type: application/json' \
     -d '{"documents":[{"id":"doc-1","title":"New team","text":"Ana Silva leads the Legal Department."}]}'
curl -s localhost:8000/v1/documents/upload -F "file=@org-chart.pdf"      # or use the form on the page
```

Real runs with Claude: set `ANTHROPIC_API_KEY` (or `ant auth login`), then
`GKG_LLM_PROVIDER=claude GKG_EXTRACTOR=claude gkg ask "..."`, or `python -m evals.run_eval --live`
(this costs money).

## Results (offline, measured)

**What was run:** `python -m evals.run_eval` on the **bundled synthetic corpus** (47 short documents
about a fictional company, "Halcyon Systems", which I wrote for this repo) and **40 questions**.
Community seed 42, top-k 4, Windows 11 ARM64 laptop, Python 3.13, CPU only. Every number below comes
from that run (`evals/results/` is git-ignored; CI uploads it as an artifact).

**What "offline" means (read this first):**

- **Extraction** replays `data/annotations.txt` (the `FixtureExtractor`). Those annotations are also
  the gold labels, so the graph is as good as the annotations. That is an upper bound on what
  Claude extraction would produce, and it's why the extraction ablation below exists.
- **Planning** replays a scripted plan per question (the plan Claude would be expected to return).
  Plans still go through the same validation and entity linking.
- **Reading/answering** uses a deterministic lexical reader instead of an LLM. It can't work out
  relation direction or time order from text, so **vector-only numbers are pessimistic.** A real
  model reading the same chunks would do better on single-hop entity questions.
- **No live Claude calls were made.** `python -m evals.run_eval --live` runs the same evaluation
  with Claude extraction, planning and answering, but **it has not been run, and there are no live
  numbers.**

### Accuracy by question type (fixture extraction)

| Question type | n | vector-only | graph-only | hybrid |
|---|---|---|---|---|
| Single-hop | 10 | **0.70** | 0.60 | 1.00 |
| &nbsp;&nbsp;of which entity lookups | 6 | 0.50 | 1.00 | 1.00 |
| &nbsp;&nbsp;of which value lookups (amounts, durations) | 4 | **1.00** | 0.00 | 1.00 |
| Multi-hop (2-3 hops) | 10 | 0.60 | 1.00 | 1.00 |
| Aggregation ("which teams depend on X") | 7 | 0.29 | 1.00 | 1.00 |
| Global (community summaries) | 1 | 1.00 | 1.00 | 1.00 |
| Temporal ("who owned Y before Z") | 7 | 0.29 | 1.00 | 1.00 |
| Unanswerable (should abstain) | 5 | 1.00 | 1.00 | 1.00 |
| **Overall** | 40 | 0.575 | 0.90 | 1.00 |

| Metric (overall) | vector-only | graph-only | hybrid |
|---|---|---|---|
| Mean answer F1 | 0.725 | 0.90 | 1.00 |
| Citation precision vs gold support docs | **0.881** | 0.778 | 0.825 |
| Citation recall vs gold support docs | 0.869 | 0.968 | 0.993 |
| Answers lexically present in cited evidence | 1.00 | 1.00 | 1.00 |
| Path edges grounded in their provenance chunk | n/a | 1.00 | 1.00 |
| LLM calls per question | **1.0** | 1.775 | 2.0 |
| Est. tokens in / out per question (incl. cached system prompt) | 348 / 9 | 466 / 12 | 559 / 15 |
| Est. cost per question (USD, assumed prices) | 0.00151 | **0.00076** | 0.00119 |
| Mean local latency (ms, fake LLM, so this is pipeline time only) | 5.1 | 0.7 | 2.1 |

Ingest-side cost, which vector-only doesn't pay: **47 extraction calls** (one per chunk), estimated
at $0.092 for the corpus at the assumed prices. Token counts are word-count estimates (about 1.33
tokens per word), priced with the defaults in `gkg/config.py`. They are useful for comparing modes,
not as real bills.

### Where vector-only wins (honestly)

- **Value lookups.** "What is the meal per diem?", "after how long do AuthHub tokens expire?" The
  schema stores entities and relations, not amounts or durations, so graph-only abstains on all 4.
  Vector-only gets 4/4. Hybrid gets them by falling back to text.
- **Cost per question and number of calls.** One reader call against two (planner + composer), and
  no ingest-time extraction at all.
- **Citation precision.** Vector cites the one chunk it read; graph answers cite every chunk
  supporting every edge on every path, which includes some outside the minimal gold set.
- **When extraction is weak** (next section), vector-only beats graph-only overall.

### Where the graph wins

- **Aggregation** (0.29 → 1.00): "Which teams depend on LedgerCore, directly or indirectly?" needs
  every dependent product and then each owner. Top-4 chunks found one team; the transitive template
  found all three, with a path for each:
  `LedgerCore <-[DEPENDS_ON]- Halcyon Pay <-[DEPENDS_ON]- Halcyon Wallet <-[OWNS]- Mobile Team`.
- **Temporal** (0.29 → 1.00): edges carry validity intervals merged across documents, so "who owned
  LedgerCore before the Core Ledger Team" is a lookup rather than a guess between two names that
  appear in the same chunk.
- **Multi-hop** (0.60 → 1.00): chains that span documents (outage → product → owner → lead).
- **Auditable answers**: every edge in an answer path cites the chunk and the verbatim quote that
  asserted it.

### Extraction quality and the ablation that matters

Scored on a hand-labelled subset (12 of 47 docs: 81 entities, 72 relations):

| Extractor | Entity P / R | Relation P / R / F1 |
|---|---|---|
| Rule-based baseline (capitalisation NER + verb patterns, no LLM) | 0.921 / 0.716 | 0.90 / 0.125 / 0.22 |
| Fixture replay (= the gold labels) | 1.0 / 1.0 by construction (not a quality result) | 1.0 / 1.0 by construction |
| Claude (`--live`) | not run | not run |

Entity resolution on the full corpus (fixture mentions, rules + trigram similarity): **pairwise
precision 1.000, recall 0.997** over 257 mentions (63 predicted entities against 62 gold). The one
miss is "2024 reorganization" vs "2024 Engineering Reorganization", which no rule links.

**QA with the rule-based extractor** (`python -m evals.run_eval --extractor rules`, same questions,
same seed):

| Question type | vector-only | graph-only | hybrid |
|---|---|---|---|
| Single-hop | 0.50 | 0.20 | 0.60 |
| Multi-hop | 0.30 | 0.10 | 0.30 |
| Aggregation | 0.14 | 0.00 | 0.00 |
| Temporal | 0.29 | 0.00 | 0.29 |
| Unanswerable | 1.00 | 1.00 | 1.00 |
| **Overall** | **0.425** | 0.225 | **0.425** |

With 12.5% relation recall, **graph-only falls below vector-only**. The graph is only as good as its
extraction. (Vector-only also drops here, because the offline reader's entity lexicon comes from the
same weaker extraction.) This is the strongest argument in the repo for measuring extraction quality
before relying on a graph. See [ADR 0005](docs/adr/0005-when-not-to-use-a-graph.md).

### Real embeddings and reranking: no clear gain here

`python -m evals.run_eval --search` measures search alone on the 35 questions with supporting
documents (four passages each, local models, no API key):

| Embeddings | Reranker | First passage is right | Any of 4 is right | Share of supporting docs in 4 |
|---|---|---|---|---|
| hashing (default) | none | 0.74 | 0.97 | 0.83 |
| hashing | local cross-encoder | 0.80 | 0.97 | 0.84 |
| fastembed | none | 0.80 | 0.91 | 0.78 |
| fastembed | local cross-encoder | 0.80 | 0.97 | 0.84 |

These questions name the entities they ask about, so shared words are enough and the offline
default stays. Questions worded differently from the documents are where real embeddings pay off
(`agentic-rag-assistant` measures that). Turn them on with `GKG_EMBEDDING_PROVIDER=fastembed` and
`GKG_RERANKER=local`.

### What was not run or verified

- **No live Claude calls.** The Claude adapter is tested against recorded responses built from the
  installed SDK's own types (request shape, `stop_reason` handling, schema validation), not against
  the API.
- The corpus is synthetic and small. Absolute numbers will not transfer to a real corpus; the
  per-type pattern is the point.

## What's implemented

| Area | Details |
|---|---|
| Documents | Upload PDF, Word, Excel, PowerPoint, HTML, CSV, JSON, Markdown or text (API, web page, `gkg ingest --docs folder`). Unchanged files are skipped, changed ones become a new version; citations name the page, slide, sheet or section |
| Storage | With Neo4j, documents, passages and their vectors are stored next to the graph. Each document is replaced in one transaction, so a failed extraction or a crash keeps the old version; several replicas take turns writing and notice each other's changes |
| Ingestion | Paragraph chunker; `Extractor` port with Claude (structured outputs), fixture replay and rule-based adapters; schema, evidence and self-loop checks; content-hash incremental re-ingest and delete; a few chunks are extracted at the same time |
| Resolution | `gkg/ingest/resolution.py`: exact/compact alias, core name, acronym, descriptor suffix, person rules, trigram similarity, version guard, alias-bridging node merges; every decision logged with the rule that fired |
| Graph store | `GraphStore` port; `NetworkXGraphStore` (MultiDiGraph) and `Neo4jGraphStore` (official driver, parameterised Cypher, unique constraint); one contract suite for both |
| Query | Planner (Claude or scripted) → `validate_plan` → lexicon linking → `path` / `history` / `latest_version` templates; Louvain communities + cached summaries for global questions; hybrid fallback |
| Answers | Entity ids, text, path citations (each edge with chunk ids and validity interval), chunk citations, plan, equivalent Cypher, usage and estimated cost |
| API & CLI | FastAPI: `POST /v1/documents`, `POST /v1/documents/upload`, `GET /v1/documents`, `DELETE /v1/documents/{id}`, `POST /v1/ask`, `GET /v1/graph/subgraph`, `/v1/graph/entities`, `/v1/graph/communities`, `/healthz`, `/readyz`, `/metrics`, `/` (Cytoscape page). CLI: `gkg ingest/documents/delete/ask/explore/communities/serve` |
| Evaluation | 40 questions (10 single-hop, 10 multi-hop, 7 aggregation + 1 global, 7 temporal, 5 unanswerable); accuracy, F1, citation P/R, support rate, edge grounding, calls/tokens/cost/latency; extraction P/R on a hand-labelled subset; resolution pairwise P/R; CI gate |
| Ops | structlog, Prometheus, multi-stage non-root Dockerfile, docker-compose (Neo4j + API + Prometheus), k8s manifests (Deployment, Service, HPA, PDB, hardened pod), GitHub Actions (lint, types, tests, eval gate, ablation, Neo4j service-container tests, Docker build), dev container |

## Claude API usage

Official `anthropic` SDK, `Anthropic()` with no arguments, `client.beta.messages.create` with
`model="claude-opus-5-5"`, `thinking={"type": "adaptive"}`, explicit `output_config.effort`
(`medium` for extraction and answers, `low` for planning and summaries) plus
`output_config.format` JSON schemas, `betas=["server-side-fallback-2026-07-01"]`,
`fallbacks="default"`, and a prompt-cached system prompt. `stop_reason` (`refusal`, `max_tokens`,
`model_context_window_exceeded`, `pause_turn`) is checked before content is used. No
`budget_tokens`, sampling parameters, assistant prefill or forced `tool_choice`. All calls are
single-turn structured outputs, so there is no tool loop. Tests never touch the real API.

## Project layout

```
gkg/
  schema.py domain.py ports.py container.py config.py observability.py names.py text.py
  adapters/    memory_graph.py (networkx), neo4j_graph.py, vector.py (hashing embedder, hybrid index),
               local_models.py (fastembed embeddings and reranker)
  extraction/  annotations.py, fixture.py (fixture replay + rule-based baseline)
  ingest/      pipeline.py, files.py, parsers.py, resolution.py, merge.py
  query/       planner.py, templates.py, engine.py, communities.py, lexicon.py, reader.py
  llm/         claude.py, fake.py, prompts.py
  api.py main.py cli.py static/graph.html
data/          corpus/ (47 synthetic docs), annotations.txt (fixtures + gold labels)
evals/         questions.jsonl, run_eval.py, metrics.py
docs/          ARCHITECTURE.md, adr/, INTERVIEW_GUIDE.md
deploy/        k8s/, prometheus.yml
```

## Configuration

`GKG_`-prefixed environment variables (`gkg/config.py`, `.env.example`): `GKG_LLM_PROVIDER`
(`fake`/`claude`), `GKG_EXTRACTOR` (`fixture`/`rules`/`claude`), `GKG_GRAPH_BACKEND`
(`memory`/`neo4j`), `GKG_NEO4J_URI`/`USER`/`PASSWORD`, `GKG_CLAUDE_EFFORT`, `GKG_TOP_K`,
`GKG_API_KEY`, `GKG_EMBEDDING_PROVIDER`, `GKG_RERANKER`, `GKG_MAX_UPLOAD_MB`,
`GKG_MAX_CHUNKS_PER_DOCUMENT`, `GKG_EXTRACTION_WORKERS`, and price settings for cost estimates.

<details>
<summary>All 32 settings with their defaults</summary>

From [`gkg/config.py`](gkg/config.py):

| Environment variable | Default | Notes |
|---|---|---|
| `GKG_ENV` | `dev` |  |
| `GKG_LLM_PROVIDER` | `fake` |  |
| `GKG_EXTRACTOR` | `fixture` |  |
| `GKG_CLAUDE_MODEL` | `claude-opus-5-5` |  |
| `GKG_CLAUDE_EFFORT` | `medium` |  |
| `GKG_CLAUDE_MAX_TOKENS` | `16000` |  |
| `GKG_CLAUDE_FALLBACKS` | `True` |  |
| `GKG_GRAPH_BACKEND` | `memory` |  |
| `GKG_NEO4J_URI` | `bolt://localhost:7687` |  |
| `GKG_NEO4J_USER` | `neo4j` |  |
| `GKG_NEO4J_PASSWORD` | empty |  |
| `GKG_NEO4J_DATABASE` | `neo4j` |  |
| `GKG_CORPUS_DIR` | `data/corpus` |  |
| `GKG_ANNOTATIONS_PATH` | `data/annotations.txt` |  |
| `GKG_QUESTIONS_PATH` | `evals/questions.jsonl` |  |
| `GKG_CHUNK_WORDS` | `120` |  |
| `GKG_TOP_K` | `4` |  |
| `GKG_EMBEDDING_PROVIDER` | `hashing` |  |
| `GKG_EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` |  |
| `GKG_EMBEDDING_DIM` | `512` | hashing only |
| `GKG_RERANKER` | `none` |  |
| `GKG_RERANK_MODEL` | `Xenova/ms-marco-MiniLM-L-6-v2` |  |
| `GKG_RERANK_CANDIDATES` | `20` |  |
| `GKG_EXTRACTION_WORKERS` | `4` | model calls at the same time per document |
| `GKG_MAX_UPLOAD_MB` | `25` |  |
| `GKG_MAX_CHUNKS_PER_DOCUMENT` | `500` | one extraction call each |
| `GKG_COMMUNITY_SEED` | `42` |  |
| `GKG_API_KEY` | empty | empty = auth disabled (dev only) |
| `GKG_LOAD_CORPUS_ON_STARTUP` | `True` | only into an empty graph |
| `GKG_PRICE_INPUT_PER_MTOK` | `5.0` |  |
| `GKG_PRICE_OUTPUT_PER_MTOK` | `25.0` |  |
| `GKG_PRICE_CACHE_READ_PER_MTOK` | `0.5` |  |

</details>

## Run in a dev container

Needs Docker Desktop and VS Code with the **Dev Containers** extension (or the `devcontainer` CLI).
Open the repo and choose **Reopen in Container**. It creates a venv at `/home/vscode/.venv`, installs
the package, and starts **Neo4j 5** as a compose service on `localhost` (Bolt 7687, browser 7474).
The integration-test variables are already set, so the Neo4j tests run instead of being skipped:

```bash
pytest -q                     # includes the Neo4j contract + end-to-end tests
python -m evals.run_eval
GKG_GRAPH_BACKEND=neo4j gkg ask "Who led Project Atlas before Marcus Bell?" --mode graph
```

Forwarded ports: 8000, 7474, 7687. CI builds the same setup and runs the tests inside it
(`.github/workflows/devcontainer.yml`).

## Limitations

- Synthetic, small corpus. Offline results measure the pipeline, not Claude; the live eval has not
  been run.
- One API key opens everything: there are no per-document permissions (`enterprise-rag-platform` and
  `agentic-rag-assistant` have them).
- Facts from uploaded files are only as good as the extractor. The offline default uses simple
  patterns for them; use `GKG_EXTRACTOR=claude` for real documents (one paid call per passage).
- Every replica keeps the passages and vectors in memory for searching. That suits thousands of
  passages; far beyond that, search inside Neo4j's vector index instead.
- Scanned pages have no text to read; the upload says which pages were skipped. There is no OCR.
- The offline reader is lexical; vector-only offline numbers understate what an LLM reader would do.
- One global question; global-search quality is essentially unmeasured.

Design decisions are documented in `docs/`.

## Glossary

| Word | Meaning |
|---|---|
| **Entity** | A thing with a name: a person, team or product |
| **Relation** | A link between two things, such as "owns" |
| **Ontology** | The list of allowed things and links |
| **Provenance** | Where a fact came from |
| **Entity resolution** | Deciding that two names mean the same thing |
| **Transaction** | Several changes saved together, or not at all |
| **Community** | A group of things that are closely linked |

## License

MIT, see [LICENSE](LICENSE).
