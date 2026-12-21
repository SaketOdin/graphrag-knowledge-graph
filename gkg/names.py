"""Name normalisation and similarity, shared by entity resolution (ingest) and entity linking
(query). Pure functions, no I/O."""

from __future__ import annotations

import math
import re
from collections import Counter

from gkg.text import fold, tokens

# Words that name the *kind* of thing rather than the thing: "Project Atlas" ~ "Atlas".
TYPE_WORDS = frozenset({"the", "project", "team", "dept", "department", "office"})
_VERSION = re.compile(r"^(v\d+|\d{4}|\d+)$")


def norm(name: str) -> str:
    toks = tokens(name)
    if toks and toks[0] == "the":
        toks = toks[1:]
    return " ".join(toks)


def compact(name: str) -> str:
    return norm(name).replace(" ", "")


def versions(name: str) -> frozenset[str]:
    """Version-like tokens. Entities whose versions differ are never merged
    ('Data Retention Policy v2' vs 'v3', 'Remote Work Policy 2021' vs '2025')."""
    return frozenset(t for t in tokens(name) if _VERSION.match(t))


def core(name: str) -> str:
    return " ".join(t for t in tokens(name) if t not in TYPE_WORDS and not _VERSION.match(t))


def acronym(name: str) -> str:
    words = [w for w in re.findall(r"[A-Za-z][A-Za-z&]*", name) if w[0].isupper() and w != "&"]
    return "".join(w[0] for w in words).lower()


def person_parts(name: str) -> tuple[str, str] | None:
    """(first, last) for a two-or-more token person name; first may be an initial like 'p'."""
    toks = tokens(name)
    if len(toks) < 2:
        return None
    return toks[0], toks[-1]


def trigram_cosine(a: str, b: str) -> float:
    """Character-trigram cosine similarity: a dependency-free 'embedding' that is robust to
    typos, accents and spacing. Deterministic, so resolution is reproducible."""

    def grams(s: str) -> Counter[str]:
        s = f"  {fold(s)} "
        return Counter(s[i : i + 3] for i in range(len(s) - 2))

    ga, gb = grams(a), grams(b)
    dot = sum(v * gb.get(k, 0) for k, v in ga.items())
    na = math.sqrt(sum(v * v for v in ga.values()))
    nb = math.sqrt(sum(v * v for v in gb.values()))
    return dot / (na * nb) if na and nb else 0.0


def slug(name: str) -> str:
    return "-".join(tokens(name)) or "entity"


def descriptor_suffix(mention: str, base: str) -> bool:
    """'Kestrel data platform' is 'Kestrel' plus a lower-case descriptor."""
    if not mention.lower().startswith(base.lower() + " "):
        return False
    rest = mention[len(base) + 1 :]
    return bool(rest) and rest == rest.lower() and not any(ch.isdigit() for ch in rest)
