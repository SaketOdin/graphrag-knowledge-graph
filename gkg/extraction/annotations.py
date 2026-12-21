"""Parser for ``data/annotations.txt``: the deterministic extraction fixtures and gold labels."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class GoldEntity:
    type: str
    mention: str
    canonical: str
    aliases: tuple[str, ...] = ()


@dataclass(frozen=True)
class GoldRelation:
    source: str
    relation: str
    target: str
    valid_from: str | None
    valid_to: str | None
    evidence: str


@dataclass
class DocAnnotation:
    doc_id: str
    entities: list[GoldEntity] = field(default_factory=list)
    relations: list[GoldRelation] = field(default_factory=list)

    def canonical_of(self, mention: str) -> str | None:
        for e in self.entities:
            if e.mention == mention or mention in e.aliases:
                return e.canonical
        return None


def parse_annotations(path: Path) -> dict[str, DocAnnotation]:
    docs: dict[str, DocAnnotation] = {}
    current: DocAnnotation | None = None
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if line.startswith("# doc:"):
            doc_id = line.split(":", 1)[1].strip()
            current = docs.setdefault(doc_id, DocAnnotation(doc_id))
            continue
        if not line or line.startswith("#"):
            continue
        if current is None:
            raise ValueError(f"line {lineno}: annotation before any '# doc:' header")
        kind, _, rest = line.partition(" ")
        parts = [p.strip() for p in rest.split("|")]
        if kind == "E":
            aliases = tuple(a.strip() for a in parts[3].split(";") if a.strip()) if len(parts) > 3 else ()
            current.entities.append(GoldEntity(parts[0], parts[1], parts[2], aliases))
        elif kind == "R":
            if len(parts) != 6:
                raise ValueError(f"line {lineno}: relation needs 6 fields, got {len(parts)}")
            current.relations.append(
                GoldRelation(parts[0], parts[1], parts[2], parts[3] or None, parts[4] or None, parts[5])
            )
        else:
            raise ValueError(f"line {lineno}: unknown record kind {kind!r}")
    return docs
