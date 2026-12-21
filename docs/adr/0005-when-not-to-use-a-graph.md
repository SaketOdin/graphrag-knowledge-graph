# ADR 0005: When not to use a knowledge graph

## Status
Accepted

## Context
A knowledge graph costs more than a vector index: an LLM extraction call per chunk at ingest, a
schema to maintain, entity resolution to tune, and a second datastore to run. This repo exists to
show when that pays off, so it also needs to say when it doesn't.

## Decision
Use the measured results (README, `python -m evals.run_eval`) to decide. Prefer **vector-only**
retrieval when:

- **Questions are single-hop lookups of values written in the text** (amounts, durations, limits,
  procedures). The graph doesn't store them; graph-only scored 0/4 on these, vector 4/4.
- **The corpus changes faster than you can afford to re-extract it**, or extraction quality is
  poor. With the rule-based extractor (relation recall 0.125), graph-only accuracy fell to 0.225,
  well below vector-only (0.425). A bad graph is worse than no graph, because it answers confidently
  from missing edges.
- **There is no stable entity vocabulary** (open-ended research notes, chat logs) and a schema would
  keep changing.
- **Cost or latency at ingest matters more than multi-hop accuracy.** Offline estimate for the
  bundled corpus: 47 extraction calls before the first question can be answered.

Use the **graph or hybrid** when questions are multi-hop, aggregations over relationships ("which
teams depend on X, directly or indirectly"), temporal ("who owned Y before Z"), or need an
auditable path as the citation. On the bundled corpus, those are the categories where vector-only
fell to 0.29-0.60 and graph or hybrid stayed at 1.0 (offline, fixture extraction).

Default to **hybrid**: graph first, text fallback for value questions and empty traversals.

## Consequences
- The graph is an addition to the vector index, not a replacement. Both are maintained, and the
  hybrid mode uses both.
- New question types should be added to the evaluation before anyone claims the graph helps with them.
