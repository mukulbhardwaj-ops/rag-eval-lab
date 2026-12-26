"""Turn documents into chunks, and text into search tokens."""

import re
from dataclasses import dataclass

from rag_lab.corpus import Document

MAX_CHUNK_CHARS = 1200
WORD = re.compile(r"[A-Za-z0-9_]+")
CAMEL = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+")
STOPWORDS = frozenset(
    "a an and are as at be by can do does for from has have how i if in into is it its me my of on "
    "or so such that the their them then this to was what when where which will with you "
    "your".split()
)


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    text: str


def chunk_document(document: Document, max_chars: int = MAX_CHUNK_CHARS) -> list[Chunk]:
    """Split on blank lines, packing paragraphs up to `max_chars`.

    Later chunks repeat the document id, so each still says what it is about on its own.
    A single paragraph longer than the limit is kept whole rather than cut mid-sentence.
    """
    chunks, current = [], ""
    for paragraph in document.text.split("\n\n"):
        if current and len(current) + len(paragraph) + 2 > max_chars:
            chunks.append(current)
            current = f"{document.id} (continued)"
        current = f"{current}\n\n{paragraph}" if current else paragraph
    chunks.append(current)
    return [Chunk(document.id, text) for text in chunks]


def plain_tokens(text: str) -> list[str]:
    """Lowercase words. `getLogger` and `get_logger` each stay one opaque token."""
    return [w for w in (m.lower() for m in WORD.findall(text)) if w not in STOPWORDS]


def code_aware_tokens(text: str) -> list[str]:
    """Also index the parts of identifiers, so "disk usage" can match `disk_usage`."""
    tokens = []
    for word in WORD.findall(text):
        whole = word.lower()
        parts = [p.lower() for p in CAMEL.findall(word)]
        tokens.append(whole)
        if parts != [whole]:
            tokens.extend(parts)
    return [t for t in tokens if t not in STOPWORDS]
