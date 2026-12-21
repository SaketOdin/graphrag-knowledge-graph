"""Text utilities: loading, chunking, normalisation, tokenisation."""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path

from gkg.domain import Chunk, Document

_WORD = re.compile(r"[a-z0-9]+")
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")
STOPWORDS = frozenset(
    [
        "a",
        "an",
        "the",
        "of",
        "to",
        "in",
        "on",
        "for",
        "and",
        "or",
        "is",
        "are",
        "was",
        "were",
        "be",
        "by",
        "with",
        "from",
        "at",
        "as",
        "that",
        "this",
        "which",
        "who",
        "whom",
        "what",
        "does",
        "do",
        "did",
        "how",
        "many",
        "much",
        "it",
        "its",
        "their",
        "there",
        "has",
        "have",
        "had",
        "will",
        "into",
        "than",
        "then",
    ]
)


def fold(text: str) -> str:
    """Lower-case and strip accents: 'Tomás' -> 'tomas'."""
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(c for c in nfkd if not unicodedata.combining(c)).lower()


def tokens(text: str) -> list[str]:
    return _WORD.findall(fold(text))


def content_tokens(text: str) -> list[str]:
    return [t for t in tokens(text) if t not in STOPWORDS]


def estimate_tokens(text: str) -> int:
    """Rough LLM token estimate (about 1.33 tokens per word). Used only by the offline fake."""
    return int(len(text.split()) * 1.33) + 1


def sentences(text: str) -> list[str]:
    out: list[str] = []
    for para in re.split(r"\n\s*\n", text):
        para = " ".join(para.split())
        if para:
            out.extend(s.strip() for s in _SENT.split(para) if s.strip())
    return out


def contains_phrase(haystack: str, phrase: str) -> bool:
    """Whole-word, accent- and case-insensitive phrase match."""
    h = " " + " ".join(tokens(haystack)) + " "
    p = " ".join(tokens(phrase))
    return bool(p) and f" {p} " in h


def parse_document(doc_id: str, raw: str) -> Document:
    title, date, body = doc_id, None, raw
    if raw.startswith("---"):
        _, front, body = raw.split("---", 2)
        for line in front.strip().splitlines():
            key, _, value = line.partition(":")
            value = value.strip().strip('"')
            if key.strip() == "title":
                title = value
            elif key.strip() == "date":
                date = value
    return Document(id=doc_id, title=title, text=body.strip(), date=date)


def load_corpus(path: Path) -> list[Document]:
    return [parse_document(p.stem, p.read_text(encoding="utf-8")) for p in sorted(path.glob("*.md"))]


def chunk_document(doc: Document, max_words: int = 120) -> list[Chunk]:
    """Paragraph-packing chunker: paragraphs are never split, so evidence quotes stay intact."""
    paras = [" ".join(p.split()) for p in re.split(r"\n\s*\n", doc.text) if p.strip()]
    chunks: list[list[str]] = []
    current: list[str] = []
    words = 0
    for para in paras:
        n = len(para.split())
        if current and words + n > max_words:
            chunks.append(current)
            current, words = [], 0
        current.append(para)
        words += n
    if current:
        chunks.append(current)
    return [
        Chunk(id=f"{doc.id}#{i}", doc_id=doc.id, index=i, text="\n\n".join(c), title=doc.title)
        for i, c in enumerate(chunks)
    ]
