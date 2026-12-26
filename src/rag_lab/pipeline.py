"""Wire the pieces together: corpus -> chunks -> retrievers."""

from pathlib import Path

from rag_lab.corpus import load_corpus
from rag_lab.ollama import Ollama
from rag_lab.retrieve import BM25, Dense, Hybrid, Retriever
from rag_lab.text import Chunk, chunk_document, code_aware_tokens, plain_tokens

CORPUS = Path("corpus/stdlib.jsonl")
CACHE = Path(".cache")
DEFAULT_RETRIEVER = "dense"  # the best variant on the dev questions


def load_chunks(path: Path = CORPUS) -> list[Chunk]:
    return [chunk for document in load_corpus(path) for chunk in chunk_document(document)]


def build_retrievers(chunks: list[Chunk], ollama: Ollama) -> dict[str, Retriever]:
    """Every variant in the comparison, from simplest to most complex."""
    bm25 = BM25(chunks, code_aware_tokens)
    vectors = ollama.embed_documents([c.text for c in chunks], CACHE)
    dense = Dense(vectors, ollama.embed_query)
    return {
        "bm25_plain": BM25(chunks, plain_tokens),
        "bm25_code_aware": bm25,
        "dense": dense,
        "hybrid": Hybrid([bm25, dense]),
    }
