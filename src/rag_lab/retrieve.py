"""Three ways to search: BM25 keywords, dense embeddings, and a fusion of both.

Every retriever returns one score per chunk. `rank_documents` turns those scores into a ranked
list of documents, using each document's best chunk.
"""

import math
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from rag_lab.text import Chunk


class Retriever(Protocol):
    def scores(self, query: str) -> np.ndarray: ...


class BM25:
    """Okapi BM25. Rare terms count more, repeats saturate (k1), long chunks are penalised (b)."""

    def __init__(self, chunks: list[Chunk], tokenize: Callable, k1: float = 1.5, b: float = 0.75):
        self.tokenize = tokenize
        self.size = len(chunks)
        counts = [Counter(tokenize(c.text)) for c in chunks]
        lengths = np.array([sum(c.values()) for c in counts], dtype=float)
        norm = k1 * (1 - b + b * lengths / lengths.mean())

        postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for i, count in enumerate(counts):
            for term, frequency in count.items():
                postings[term].append((i, frequency))
        self.index = {}
        for term, entries in postings.items():
            ids = np.array([i for i, _ in entries])
            tf = np.array([f for _, f in entries], dtype=float)
            idf = math.log(1 + (self.size - len(ids) + 0.5) / (len(ids) + 0.5))
            self.index[term] = (ids, idf * tf * (k1 + 1) / (tf + norm[ids]))

    def scores(self, query: str) -> np.ndarray:
        total = np.zeros(self.size)
        for term in self.tokenize(query):
            if term in self.index:
                ids, weights = self.index[term]
                total[ids] += weights
        return total


class Dense:
    """Cosine similarity between embeddings. Vectors must already have length 1."""

    def __init__(self, vectors: np.ndarray, embed_query: Callable[[str], np.ndarray]):
        self.vectors = vectors
        self.embed_query = embed_query

    def scores(self, query: str) -> np.ndarray:
        return self.vectors @ self.embed_query(query)


class Hybrid:
    """Reciprocal rank fusion: combine ranks, not scores, because the two scales differ."""

    def __init__(self, retrievers: list[Retriever], k: int = 60):
        self.retrievers = retrievers
        self.k = k

    def scores(self, query: str) -> np.ndarray:
        fused = 0.0
        for retriever in self.retrievers:
            scores = retriever.scores(query)
            ranks = np.empty(len(scores))
            ranks[np.argsort(-scores, kind="stable")] = np.arange(1, len(scores) + 1)
            # A chunk with no keyword match has no meaningful rank, so it earns nothing.
            fused = fused + np.where(scores > 0, 1 / (self.k + ranks), 0)
        return fused


@dataclass(frozen=True)
class Hit:
    doc_id: str
    score: float
    text: str


def rank_documents(retriever: Retriever, chunks: list[Chunk], query: str, top_k: int) -> list[Hit]:
    scores = retriever.scores(query)
    hits: dict[str, Hit] = {}
    for i in np.argsort(-scores, kind="stable"):
        if scores[i] <= 0 or len(hits) == top_k:
            break
        chunk = chunks[i]
        hits.setdefault(chunk.doc_id, Hit(chunk.doc_id, float(scores[i]), chunk.text))
    return list(hits.values())
