# ADR 0001: Schema-first extraction with structured outputs

## Status
Accepted

## Context
Open-ended "extract all triples" prompts produce a graph that is hard to query: the same fact shows
up as `owns`, `is owner of`, `maintains`, `responsible for`; entity types drift; relations point
between the wrong kinds of things. Queries then have to guess the vocabulary, which pushes you
back towards free-form LLM-written queries (see ADR 0003).

## Decision
- A small, typed ontology in `gkg/schema.py`: 6 entity types and 10 relation types, each relation
  with allowed source/target types and a flag for whether it is time-bounded.
- Claude extracts per chunk with `output_config.format` = a JSON schema whose `type` and `relation`
  fields are enums taken from that ontology. Endpoint-type compatibility can't be expressed in the
  JSON schema, so it is checked in code (`is_valid_triple`), and violations are dropped and counted
  (`gkg_dropped_relations_total{reason="schema_violation"}`).
- Every relation must carry a verbatim `evidence` quote. The pipeline checks that the quote occurs
  in the chunk; if it doesn't, the relation is dropped (`evidence_not_in_chunk`). This is a cheap
  guard against invented facts, and it gives every edge a quotable citation.
- Temporal fields (`valid_from`, `valid_to`) are only filled when the text states them.

## Consequences
- Anything outside the schema is invisible to graph queries. Value questions ("what is the meal per
  diem?") have no home in this graph, and that is exactly where vector retrieval wins in the
  evaluation. Hybrid mode exists for that reason.
- Changing the schema means re-extracting. Content hashes make that a deliberate, incremental job
  (only changed documents are re-extracted).
- The offline CI path replays the same structure from `data/annotations.txt`, so the pipeline after
  extraction is tested exactly as it would run with Claude.
