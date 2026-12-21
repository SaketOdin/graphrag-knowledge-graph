# ADR 0002: Entity resolution with ordered rules plus similarity, and a version guard

## Status
Accepted

## Context
Documents call the same thing by different names: "Priya Raman", "Priya", "P. Raman"; "Project
Atlas", "Atlas"; "DRP v3", "Data Retention Policy v3"; "Tomás Ortega", "Tomas Ortega". Without
resolution a graph has several half-connected copies of each entity and multi-hop queries break.
Over-merging is worse than under-merging, though: "Data Retention Policy v2" and "v3" are
different policies, and "Mark Bellamy" is not "Marcus Bell".

## Decision
Resolution (`gkg/ingest/resolution.py`) only compares entities of the same type and tries rules in
order of precision, recording which rule fired:

1. exact match on a normalised or space-free alias (accents folded)
2. version guard: differing version tokens (`v2`/`v3`, `2021`/`2025`) never merge
3. core-name match after dropping kind words ("Project", "Team", "Office")
4. acronym with the same version ("DRP v3")
5. lower-case descriptor suffix ("Kestrel data platform")
6. people: initial + surname, nickname prefix ("Dan"/"Daniel") with the same surname, and a bare
   first name only if exactly one person with that first name is already mentioned in the same document
7. character-trigram cosine similarity >= 0.88 (same type, same versions, same surname for people)

If one mention's names match two existing nodes (for example a glossary line saying "HPay" before
the product page says "Halcyon Pay (HPay)"), the nodes are merged and their edges re-pointed.

The similarity "embedding" is character trigrams, which is deterministic, has no dependencies and
handles typos and accents. A sentence-embedding model would also catch paraphrases ("the ledger
service"), but at that point an LLM adjudication step for borderline pairs would be the better
upgrade.

## Consequences
- Measured on the bundled corpus (257 mentions, 62 gold entities): pairwise precision 1.0, recall
  0.997. The one miss, "2024 reorganization" vs "2024 Engineering Reorganization", is a deliberate
  conservative miss: no rule links them, and the similarity is below the threshold.
- The rules are auditable: `IngestReport.resolution_rules` counts each rule, and every decision is
  in `resolution_log`.
- Resolution state is rebuilt from the store after a document is removed, so a merge that relied on
  a deleted document does not linger in the index.
