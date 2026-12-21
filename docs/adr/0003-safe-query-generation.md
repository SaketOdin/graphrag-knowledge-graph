# ADR 0003: Query templates chosen by the model, not model-written Cypher

## Status
Accepted

## Context
The obvious way to do question-to-graph is "ask the LLM to write Cypher and run it". That has
three problems:

1. **Safety.** Model output is untrusted. Text in a document or question can steer it ("...and then
   `DETACH DELETE` everything"). A read-only database user helps, but resource-exhaustion queries
   (unbounded variable-length paths, cartesian products) are still read-only.
2. **Correctness.** Free-form Cypher fails quietly: wrong direction on a relationship, a property
   that doesn't exist, a label typo. You get an empty result and an "I don't know" that looks fine.
3. **Testability.** You can't unit-test the space of all Cypher a model might write.

## Decision
- The planner (Claude structured output, or the scripted fake offline) returns a `QueryPlan`: one of
  five templates (`path`, `history`, `latest_version`, `attribute`, `global`) plus typed
  parameters: an anchor mention, up to 3 hops (relation enum, direction, transitive flag), a target
  type, `before`/`as_of` for time questions.
- `validate_plan` checks everything before execution: the template is in the closed set; relations
  and types are schema enums; each hop can start from the types the previous hop reaches; the target
  type is reachable; `history` uses a time-bounded relation; dates match `YYYY-MM`; transitive depth
  is capped at 4. A rejected plan becomes an abstention plus a metric, never a query.
- Mentions are linked to node ids by the lexicon (exact, core-name, surname rules, trigram
  similarity), and the linker returns nothing rather than a weak guess.
- Templates run through the `GraphStore` port. The Neo4j adapter uses parameterised Cypher. Labels
  and relationship types can't be parameters in Cypher, so they are the only values spliced into
  query text, and only after an allowlist check against the schema.
- The equivalent Cypher for each plan is returned to the caller (`cypher_for`) for transparency.

## Consequences
- Questions that don't fit a template can't be answered by the graph. Hybrid mode falls back to text,
  and the template set is the place to extend, with a test for each new template.
- The plan is small and has a schema, so planning can run at `effort: low`.
- If free-form Cypher is ever needed (analyst tooling, say), it should go through a separate,
  read-only, row-limited, timeout-bounded path with its own validator. It is not part of the
  question-answering path.
