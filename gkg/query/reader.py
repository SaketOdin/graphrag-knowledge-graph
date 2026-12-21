"""Deterministic lexical reader: the offline stand-in for an LLM reading retrieved chunks.

It sees only the retrieved text plus an entity lexicon (a stand-in for a model's ability to
recognise names and their types). It never sees graph edges. For each hop of the plan it looks
for sentences that mention a current entity (allowing the previous sentence as a coreference
window, e.g. "She reports to ...") and a cue word for the relation, and collects entities of the
right type from those sentences. It cannot tell relation direction or order events in time, which
is exactly the kind of reasoning a real model does better; README results label it as such.
"""

from __future__ import annotations

from gkg.domain import Chunk, Draft, Hop, QueryPlan
from gkg.query.lexicon import Lexicon
from gkg.schema import RELATIONS, far_end_types
from gkg.text import content_tokens, sentences, tokens

_TRANSITIVE_ROUNDS = 3


def _windows(chunks: list[Chunk]) -> list[tuple[str, str, str]]:
    """(chunk_id, sentence, window text = previous sentence + sentence)."""
    out = []
    for c in chunks:
        prev = ""
        for s in sentences(c.text):
            out.append((c.id, s, f"{prev} {s}"))
            prev = s
    return out


def read(question: str, plan: QueryPlan, chunks: list[Chunk], lexicon: Lexicon) -> Draft:
    wins = _windows(chunks)
    anchor = lexicon.link(plan.anchor) if plan.anchor else None

    if plan.template == "global":
        names: list[str] = []
        for c in chunks:
            for nid in lexicon.ids_in(c.text):
                n = lexicon.nodes[nid]
                if n.name not in names:
                    names.append(n.name)
        return Draft(abstain=not names, text="Related: " + ", ".join(names), entity_names=names,
                     cited=[c.id for c in chunks])

    if anchor is None or not any(anchor.id in lexicon.ids_in(w) for _, _, w in wins):
        return Draft(abstain=True, text="The retrieved passages do not mention the subject.")

    if plan.template == "attribute":
        kws = {t for k in plan.keywords for t in content_tokens(k)}
        best: tuple[int, str, str] = (0, "", "")
        for cid, s, w in wins:
            if anchor.id not in lexicon.ids_in(w) and anchor.id not in lexicon.ids_in(
                    next((c.text for c in chunks if c.id == cid), "")):
                continue
            score = len(kws & set(tokens(s)))
            if score > best[0]:
                best = (score, s, cid)
        if best[0] == 0:
            return Draft(abstain=True, text="No passage states that value.")
        return Draft(text=best[1], cited=[best[2]])

    hops = list(plan.hops)
    if plan.template == "latest_version":
        hops = [Hop(relation="SUPERSEDES", direction="in", transitive=True)]
    frontier = {anchor.id}
    used: list[str] = []
    for hop in hops:
        allowed = far_end_types(hop.relation, hop.direction)
        cues = set(RELATIONS[hop.relation].keywords)
        found: set[str] = set()
        layer = set(frontier)
        for _ in range(_TRANSITIVE_ROUNDS if hop.transitive else 1):
            new: set[str] = set()
            for cid, s, w in wins:
                if not (layer & set(lexicon.ids_in(w))) or not (cues & set(tokens(s))):
                    continue
                for nid in lexicon.ids_in(s):
                    if nid in layer or nid == anchor.id or nid in found:
                        continue
                    if lexicon.nodes[nid].type in allowed:
                        new.add(nid)
                        if cid not in used:
                            used.append(cid)
            found |= new
            layer = new
            if not layer:
                break
        frontier = found
    if plan.target_type:
        frontier = {n for n in frontier if lexicon.nodes[n].type == plan.target_type}
    if plan.before:
        ref = lexicon.link(plan.before)
        if ref:
            frontier.discard(ref.id)
    if not frontier:
        return Draft(abstain=True, text="The retrieved passages do not answer this.")
    names = sorted(lexicon.nodes[n].name for n in frontier)
    text = str(len(names)) if plan.aggregate == "count" else ", ".join(names)
    return Draft(text=text, entity_names=names, cited=used)
