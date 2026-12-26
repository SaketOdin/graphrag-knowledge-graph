"""Offline extractors behind the ``Extractor`` port.

* ``FixtureExtractor`` replays ``data/annotations.txt`` as if it were Claude's structured output
  for each chunk (entities whose mention occurs in the chunk, relations whose evidence quote
  occurs in the chunk). Gold canonical ids are stripped. This is the CI default: deterministic and
  free. Because the fixtures *are* the gold labels, its extraction scores are 1.0 by construction
  and are not reported as a quality measurement.
* ``RuleBasedExtractor`` is a genuinely independent, no-LLM baseline (capitalisation NER + verb
  patterns). Its precision/recall against the gold subset is a real measurement, and running the
  QA eval on top of it shows how answer quality degrades with a weaker extractor.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from gkg.domain import Chunk, ExtractedEntity, ExtractedRelation, ExtractionResult, Usage
from gkg.extraction.annotations import DocAnnotation, parse_annotations
from gkg.llm import prompts
from gkg.ports import Extractor
from gkg.schema import EXTRACTION_SCHEMA, is_valid_triple
from gkg.text import contains_phrase, estimate_tokens, sentences


def _estimated_usage(chunk: Chunk, result: ExtractionResult) -> Usage:
    system = prompts.EXTRACTION_SYSTEM + json.dumps(EXTRACTION_SCHEMA)
    return Usage(
        llm_calls=1,
        input_tokens=estimate_tokens(chunk.text) + 40,
        cache_read_tokens=estimate_tokens(system),
        output_tokens=estimate_tokens(result.model_dump_json()) // 2 + 20,
        estimated=True,
    )


class FixtureExtractor:
    name = "fixture"

    def __init__(self, annotations: dict[str, DocAnnotation], fallback: Extractor | None = None) -> None:
        self._ann = annotations
        self._fallback = fallback  # for documents that have no annotations, such as uploads
        self.calls = 0

    @classmethod
    def from_file(cls, path: Path, fallback: Extractor | None = None) -> FixtureExtractor:
        return cls(parse_annotations(path), fallback)

    def extract(self, chunk: Chunk) -> tuple[ExtractionResult, Usage]:
        self.calls += 1
        ann = self._ann.get(chunk.doc_id)
        if ann is None and self._fallback is not None:
            return self._fallback.extract(chunk)
        result = ExtractionResult()
        if ann is not None:
            flat = " ".join(chunk.text.split())
            seen: set[tuple[str, str]] = set()
            for e in ann.entities:
                if contains_phrase(chunk.text, e.mention) and (e.mention, e.type) not in seen:
                    seen.add((e.mention, e.type))
                    result.entities.append(
                        ExtractedEntity(name=e.mention, type=e.type, aliases=list(e.aliases))  # type: ignore[arg-type]
                    )
            for r in ann.relations:
                if r.evidence in flat:
                    result.relations.append(
                        ExtractedRelation(
                            source=r.source,
                            relation=r.relation,  # type: ignore[arg-type]
                            target=r.target,
                            valid_from=r.valid_from,
                            valid_to=r.valid_to,
                            evidence=r.evidence,
                        )
                    )
        return result, _estimated_usage(chunk, result)


# ------------------------------------------------------------------ rule-based baseline
_CAP_SEQ = re.compile(
    r"\b(?:[A-Z][\w\u00C0-\u017F]*\.?)(?:\s+(?:&|and|of)\s+[A-Z][\w\u00C0-\u017F]*|\s+[A-Z][\w\u00C0-\u017F]*"
    r"|\s+v\d+|\s+\d{4})*"
)
_SKIP_FIRST = frozenset(
    [
        "The",
        "A",
        "An",
        "In",
        "On",
        "From",
        "Until",
        "Since",
        "Before",
        "After",
        "Every",
        "Each",
        "Both",
        "All",
        "Only",
        "No",
        "Why",
        "Does",
        "My",
        "Your",
        "Our",
        "When",
        "While",
        "Access",
        "Transaction",
        "Expenses",
        "Employees",
        "Support",
        "Escalations",
        "Questions",
        "Welcome",
        "Congratulations",
        "Reminder",
        "Passkey",
        "Ownership",
        "Effective",
        "Halcyon",
        "It",
        "She",
        "He",
        "They",
        "This",
        "That",
        "Engineering",
    ]
)
_ORG_SUFFIX = ("Team", "Department", "Office", "Operations", "Systems", "Engineering", "Compliance")

# (pattern between the two mentions, relation, reversed?)
_VERBS: list[tuple[re.Pattern[str], str, bool]] = [
    (re.compile(r"^\s*(?:is\s+)?led\s+by\s*$"), "LEADS", True),
    (re.compile(r"^\s*(?:now\s+)?leads\s+(?:the\s+)?$"), "LEADS", False),
    (re.compile(r"\breports?\s+(?:directly\s+)?to\s*$"), "REPORTS_TO", False),
    (re.compile(r"^\s*(?:is\s+)?owned\s+by\s+(?:the\s+)?$"), "OWNS", True),
    (re.compile(r"^\s*(?:also\s+)?owns?\s+(?:the\s+)?$"), "OWNS", False),
    (re.compile(r"^\s*(?:still\s+)?depends\s+on\s*$"), "DEPENDS_ON", False),
    (re.compile(r"^\s*supersedes\s+(?:the\s+)?$"), "SUPERSEDES", False),
    (re.compile(r"^\s*(?:is\s+)?part\s+of\s+(?:the\s+)?$"), "PART_OF", False),
    (re.compile(r"\bworks?\s+for\s+(?:the\s+)?$"), "WORKS_FOR", False),
    (re.compile(r"^\s*delivers\s+$"), "DELIVERS", False),
    (re.compile(r"^\s*governs\s+$"), "GOVERNS", False),
    (re.compile(r"^\s*(?:is\s+)?governed\s+by\s+(?:the\s+)?$"), "GOVERNS", True),
    (re.compile(r"^\s*affected\s+$"), "AFFECTED", False),
]


def _guess_type(name: str) -> str | None:
    words = name.split()
    if words[0] == "Project" and len(words) > 1:
        return "Project"
    if "Policy" in words:
        return "Policy"
    if words[-1] in _ORG_SUFFIX:
        return "Organization"
    if "Reorganization" in words:
        return "Event"
    if len(words) == 2 and all(w[0].isupper() and w.replace(".", "").isalpha() for w in words):
        return "Person"
    if len(words) == 1 and re.search(r"[a-z][A-Z]", name):
        return "Product"  # CamelCase single token: LedgerCore, AuthHub
    return None


class RuleBasedExtractor:
    name = "rules"

    def __init__(self) -> None:
        self.calls = 0

    def _mentions(self, sentence: str) -> list[tuple[int, int, str, str]]:
        out = []
        for m in _CAP_SEQ.finditer(sentence):
            text = m.group(0).strip().rstrip(".")
            words = text.split()
            while words and words[0] in _SKIP_FIRST and len(words) > 1:
                words = words[1:]
            text = " ".join(words)
            if not text or text in _SKIP_FIRST:
                continue
            etype = _guess_type(text)
            if etype:
                start = sentence.find(text, m.start())
                out.append((start, start + len(text), text, etype))
        return out

    def extract(self, chunk: Chunk) -> tuple[ExtractionResult, Usage]:
        self.calls += 1
        result = ExtractionResult()
        seen: set[str] = set()
        for sent in sentences(chunk.text):
            ments = self._mentions(sent)
            for _, _, text, etype in ments:
                if text not in seen:
                    seen.add(text)
                    result.entities.append(ExtractedEntity(name=text, type=etype))  # type: ignore[arg-type]
            for (_, end_a, a, ta), (start_b, _, b, tb) in zip(ments, ments[1:], strict=False):
                between = sent[end_a:start_b]
                for pattern, rel, rev in _VERBS:
                    if pattern.search(between):
                        src, dst, ts, td = (b, a, tb, ta) if rev else (a, b, ta, tb)
                        if is_valid_triple(ts, rel, td):
                            result.relations.append(
                                ExtractedRelation(
                                    source=src,
                                    relation=rel,  # type: ignore[arg-type]
                                    target=dst,
                                    evidence=sent.rstrip("."),
                                )
                            )
                        break
        return result, Usage()  # no LLM involved
