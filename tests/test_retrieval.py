from pathlib import Path

import numpy as np
import pytest

from rag_lab.corpus import Document, load_corpus
from rag_lab.evaluate import evaluate_retrieval, hit_rate, load_questions
from rag_lab.pipeline import load_chunks
from rag_lab.retrieve import BM25, Dense, Hybrid, rank_documents
from rag_lab.text import Chunk, chunk_document, code_aware_tokens, plain_tokens

ROOT = Path(__file__).parent.parent
CHUNKS = [
    Chunk("shutil.disk_usage", "shutil.disk_usage Return total, used and free space"),
    Chunk("shutil.rmtree", "shutil.rmtree Recursively delete a directory tree"),
    Chunk("math.gcd", "math.gcd Greatest common divisor"),
]


def test_code_aware_tokens_split_identifiers():
    assert code_aware_tokens("disk_usage") == ["disk_usage", "disk", "usage"]
    assert code_aware_tokens("getLogger") == ["getlogger", "get", "logger"]
    assert plain_tokens("disk_usage") == ["disk_usage"]


def test_bm25_finds_parts_of_identifiers_only_when_code_aware():
    assert rank_documents(BM25(CHUNKS, code_aware_tokens), CHUNKS, "disk usage", 3)[0].doc_id == (
        "shutil.disk_usage"
    )
    assert rank_documents(BM25(CHUNKS, plain_tokens), CHUNKS, "disk usage", 3) == []


def test_bm25_matches_a_hand_calculation():
    chunks = [Chunk("a", "cat cat dog"), Chunk("b", "dog"), Chunk("c", "bird fish")]
    # idf = ln(1 + 2.5/1.5); tf = 2, length 3, average length 2, k1 = 1.5, b = 0.75
    expected = np.log(1 + 2.5 / 1.5) * 2 * 2.5 / (2 + 1.5 * (0.25 + 0.75 * 3 / 2))
    assert BM25(chunks, plain_tokens).scores("cat") == pytest.approx([expected, 0, 0])


class Fixed:
    def __init__(self, *scores):
        self._scores = np.array(scores, dtype=float)

    def scores(self, query):
        return self._scores


def test_hybrid_rewards_agreement_and_ignores_non_matches():
    scores = Hybrid([Fixed(3, 2, 0), Fixed(0.1, 0.9, 0.8)], k=60).scores("q")
    assert scores == pytest.approx([1 / 61 + 1 / 63, 1 / 62 + 1 / 61, 1 / 62])


def test_documents_are_ranked_by_their_best_chunk():
    chunks = [Chunk("a", "1"), Chunk("b", "1"), Chunk("a", "2")]
    hits = rank_documents(Fixed(0.1, 0.5, 0.9), chunks, "q", 5)
    assert [(h.doc_id, h.text) for h in hits] == [("a", "2"), ("b", "1")]


def test_dense_uses_cosine_similarity():
    retriever = Dense(np.eye(3, dtype=np.float32), lambda _: np.array([0, 1, 0]))
    assert rank_documents(retriever, CHUNKS, "q", 1)[0].doc_id == "shutil.rmtree"


def test_chunking_loses_nothing_and_keeps_the_title():
    paragraphs = [f"paragraph {i} " + "x" * 80 for i in range(20)]
    document = Document("mod.f", "function", "\n\n".join(["mod.f()", *paragraphs]))
    chunks = chunk_document(document, max_chars=300)
    assert len(chunks) > 1
    assert all(c.text.startswith("mod.f") and len(c.text) <= 300 for c in chunks)
    joined = "\n\n".join(c.text for c in chunks)
    assert all(p in joined for p in paragraphs)


def test_every_gold_document_exists():
    known = {d.id for d in load_corpus(ROOT / "corpus/stdlib.jsonl")}
    questions = load_questions(ROOT / "eval/questions.yaml")
    assert len({q.id for q in questions}) == len(questions)
    for q in questions:
        assert bool(q.gold) == (q.type != "unanswerable"), q.id
        assert any(g in known for g in q.gold) or not q.gold, q.id


def test_keyword_search_quality_has_not_regressed():
    """A quality gate that needs no model, so it can run on every commit."""
    chunks = load_chunks(ROOT / "corpus/stdlib.jsonl")
    questions = load_questions(ROOT / "eval/questions.yaml", "dev")
    rows = evaluate_retrieval(BM25(chunks, code_aware_tokens), chunks, questions)
    assert hit_rate([r for r in rows if r["type"] == "keyword"], 5) >= 0.8
