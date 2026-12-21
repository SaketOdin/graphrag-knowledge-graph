# ADR 0004: Local (path) search and global (community) search are separate tools

## Status
Accepted

## Context
"Who leads the team that owns AuthHub?" is local: start at one entity and walk a few edges.
"Give an overview of the payments and ledger area" is global: no single anchor, and the answer is
spread across many documents. Vector top-k does badly on global questions because it returns k
similar chunks, not coverage. GraphRAG-style systems handle global questions by clustering the graph
into communities and summarising each one in advance.

## Decision
- **Local:** `path`, `history`, and `latest_version` templates over the graph. Answers cite the paths
  they used, and each edge on a path cites the chunks that asserted it.
- **Global:** Louvain communities (networkx, `seed=42` for reproducibility; ended relationships carry
  half weight so history doesn't glue communities together). One LLM summary per community with two
  or more members, cached per graph version, so it is rebuilt only after ingestion changes something.
  At query time, map-reduce: summaries are scored against the question and the top ones are
  combined into the answer, citing `community:<id>`.
- The planner picks between them (`template: "global"`).

## Consequences
- Summaries cost one LLM call per community at build time (6 communities on the bundled corpus).
  The offline fake builds them from templates, so only the plumbing is tested in CI, not summary
  quality.
- Louvain is used instead of Leiden because it ships with networkx (no compiled dependency). On a
  graph this small the difference doesn't matter; for large graphs, `graspologic`/`leidenalg` with
  hierarchical levels would be the upgrade.
- The evaluation has only one global question, scored by whether required entities are mentioned.
  That is a weak signal and is labelled as such.
