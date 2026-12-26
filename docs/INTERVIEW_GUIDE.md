# Interview guide

How to walk through this project in 5, 15 or 45 minutes, and the questions it tends to raise.

## 30-second pitch
"My other two RAG repos do vector retrieval. This one asks when a knowledge graph is worth the extra
cost. It extracts a typed graph with Claude structured outputs, resolves entities, keeps provenance
on every edge, and answers through validated query templates rather than LLM-written Cypher. Then it
compares vector-only, graph-only and hybrid on 40 questions. The graph wins on multi-hop,
aggregation and temporal questions. Vector wins on value lookups, and wins outright when extraction
is weak. The README reports both."

## 5-minute demo
1. `gkg ask "Which teams depend on LedgerCore, directly or indirectly?" --mode all`: vector finds one
   team, graph finds three, each with a path and a citation per edge.
2. `gkg ask "What is the meal per diem in the Travel and Expense Policy?" --mode all`: graph abstains
   (no attribute values in the schema), vector and hybrid answer.
3. `python -m evals.run_eval`: the per-type table, then `--extractor rules` to show the graph
   collapsing when extraction is weak.

## Likely questions and short answers

**Why not let the LLM write Cypher?** Untrusted output going into a database, silent wrong answers
(direction, label typos) and nothing you can test. A closed set of templates with typed parameters
is validated before anything runs, and the equivalent Cypher is shown. See ADR 0003.

**How do you stop the extractor hallucinating edges?** Enums from the schema, endpoint-type checks,
and a verbatim evidence quote that has to appear in the chunk. Failures are dropped and counted by
reason. Every edge then has a quote to cite.

**How does entity resolution avoid over-merging?** Same type only, rules ordered by precision, a
version guard (v2 vs v3, 2021 vs 2025), surname must match for people, and first names resolve only
within the same document. The one miss on the corpus is a conservative miss. See ADR 0002.

**Incremental updates?** Content hash per document. Unchanged documents cost nothing. A changed
document has its assertions removed (each edge stores per-chunk assertions), orphans are pruned, and
validity intervals are recomputed from what is left, so another document's citation of the same fact
survives. That is tested on both stores.

**Why are the offline numbers so high for graph/hybrid?** Because the offline extractor replays the
gold annotations and the planner replays scripted plans. Offline, the eval measures the pipeline
(resolution, linking, traversal, citations), not Claude. The rule-based ablation shows what weaker
extraction does: graph accuracy goes from 0.9 to 0.225. A live run is a single command, but it has
not been run yet, and the README says so.

**Isn't the vector baseline a strawman?** It uses the sibling repos' recipe (dense + BM25, RRF). The
weak part offline is the *reader*: a lexical stand-in for an LLM that can't work out relation
direction or time order. With Claude reading the chunks, vector accuracy would very likely be
higher, especially on single-hop entity questions. The retrieval limits (top-k missing some of the
dependents for an aggregation) would stay.

**Cost?** Graph adds one extraction call per chunk at ingest (47 for this corpus) and a planner call
per question. Per question, graph context is smaller (paths instead of chunks). All offline cost
numbers are word-count estimates priced at the configured rates, and are labelled that way.

**Global questions?** Louvain communities (seeded), one summary per community cached per graph
version, map-reduce at query time. There is only one global question in the eval, which is a weak
signal.

**What would you do next?** Run the live eval. Add an LLM adjudicator for borderline resolution
pairs. Store chunks and vectors in Neo4j so there's one datastore. Push templates down to single
Cypher queries. Add more global questions with rubric grading.

**What happens if extraction fails half-way through a document, or two servers write at once?**
All model calls run before anything is written. Then one Neo4j transaction removes the old version,
adds the new entities, facts, passages and vectors, and raises the stored version. A failure leaves
the old version complete. Raising the version locks one node, so writers take turns; every process
compares the version before answering and reloads if it changed. Tests run two processes against a
real Neo4j and also stop one mid-write (`tests/test_documents.py`).

## Code tour (15 minutes)
- `gkg/schema.py`: the ontology and the extraction JSON schema
- `gkg/ingest/pipeline.py`, `resolution.py`, `merge.py`: ingest, resolution, provenance
- `gkg/query/planner.py`, `templates.py`, `engine.py`: the safety boundary, traversal, and modes
- `gkg/adapters/neo4j_graph.py`: parameterised Cypher with allowlisted labels
- `evals/run_eval.py`, `metrics.py`: scoring and the CI gate
