"""Files to documents: one upload, or every supported file in a folder."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from gkg.domain import Document, TextSection
from gkg.ingest.parsers import PARSERS, file_suffix, parse
from gkg.text import parse_document

_MARKDOWN = {".md", ".markdown"}


def document_id(filename: str) -> str:
    """A readable id from a filename: ``handbook.md`` -> ``handbook``, ``Q3 plan.pdf`` -> ``Q3-plan.pdf``."""
    name = filename.replace("\\", "/").rsplit("/", 1)[-1]
    base = name.rsplit(".", 1)[0] if file_suffix(name) in _MARKDOWN else name
    slug = re.sub(r"[^A-Za-z0-9._\-]+", "-", base).strip("-.")[:180]
    if not base.isascii():  # letters were lost, so two names could end up the same
        slug = f"{slug}-{hashlib.sha256(name.encode()).hexdigest()[:8]}".strip("-")
    return slug or "document"


def read_document(filename: str, data: bytes, doc_id: str | None = None) -> tuple[Document, str | None]:
    """Returns the document and a warning about anything that could not be read.
    Raises ``ValueError`` for files that can't be read at all."""
    name = filename.replace("\\", "/").rsplit("/", 1)[-1]
    doc_id = doc_id or document_id(name)
    parsed = parse(name, data)
    if file_suffix(name) in _MARKDOWN:
        doc = parse_document(doc_id, parsed.sections[0].text)
        doc.source = name
        return doc, parsed.warning
    sections = [TextSection(text=s.text, location=s.location) for s in parsed.sections if s.text.strip()]
    return Document(id=doc_id, title=name.rsplit(".", 1)[0].strip() or name, source=name,
                    text="\n\n".join(s.text for s in sections), sections=sections), parsed.warning


def load_folder(path: Path) -> list[Document]:
    if not path.is_dir():
        raise NotADirectoryError(f"{path} is not a folder")
    docs = []
    for p in sorted(path.iterdir()):
        if p.is_file() and file_suffix(p.name) in PARSERS:
            try:
                docs.append(read_document(p.name, p.read_bytes())[0])
            except ValueError as exc:
                raise ValueError(f"{p.name}: {exc}") from exc
    return docs
