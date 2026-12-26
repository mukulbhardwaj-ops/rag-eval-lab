"""Measure retrieval and answers separately, so a failure can be traced to the right stage."""

import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import httpx
import numpy as np
import yaml

from rag_lab.answer import Answer, Generator, answer_question
from rag_lab.retrieve import Hit, Retriever, rank_documents
from rag_lab.text import Chunk


@dataclass(frozen=True)
class Question:
    id: str
    split: str
    type: str
    question: str
    gold: list[str] = field(default_factory=list)
    expect: str = ""


def load_questions(path: Path, split: str | None = None) -> list[Question]:
    questions = [Question(**raw) for raw in yaml.safe_load(path.read_text())]
    return [q for q in questions if split in (None, q.split)]


def first_gold_rank(hits: list[Hit], gold: list[str]) -> int | None:
    return next((i for i, hit in enumerate(hits, 1) if hit.doc_id in gold), None)


def evaluate_retrieval(
    retriever: Retriever, chunks: list[Chunk], questions: list[Question], depth: int = 10
) -> list[dict]:
    rows = []
    for q in questions:
        if not q.gold:
            continue
        started = time.perf_counter()
        hits = rank_documents(retriever, chunks, q.question, depth)
        rows.append({
            "id": q.id, "type": q.type, "rank": first_gold_rank(hits, q.gold),
            "ms": 1000 * (time.perf_counter() - started),
            "top5": [h.doc_id for h in hits[:5]],
        })  # fmt: skip
    return rows


def hit_rate(rows: list[dict], k: int) -> float:
    """Share of questions with a correct document in the top k."""
    return float(np.mean([r["rank"] is not None and r["rank"] <= k for r in rows]))


def mrr(rows: list[dict]) -> float:
    """Mean reciprocal rank: 1.0 if the right document is always first, 0.5 if always second."""
    return float(np.mean([1 / r["rank"] if r["rank"] else 0 for r in rows]))


def bootstrap_difference(
    a: list[dict], b: list[dict], k: int = 5, samples: int = 10_000, seed: int = 0
) -> tuple[float, float, float]:
    """Hit-rate@k of b minus a, with a 95% interval from resampling the same questions."""
    if [r["id"] for r in a] != [r["id"] for r in b]:
        raise ValueError("Both runs must cover the same questions in the same order")

    def hits(rows):
        return np.array([r["rank"] is not None and r["rank"] <= k for r in rows], dtype=float)

    difference = hits(b) - hits(a)
    picks = np.random.default_rng(seed).integers(0, len(difference), (samples, len(difference)))
    low, high = np.percentile(difference[picks].mean(axis=1), [2.5, 97.5])
    return float(difference.mean()), float(low), float(high)


def _states_the_answer(q: Question, text: str) -> bool:
    if q.expect:
        return re.search(q.expect, text, re.IGNORECASE | re.DOTALL) is not None
    names = {gold.rsplit(".", 1)[-1] for gold in q.gold}
    return any(re.search(rf"\b{re.escape(name)}\b", text) for name in names)


def label_answer(q: Question, hits: list[Hit], answer: Answer) -> str:
    """'correct', or the first stage that went wrong."""
    if answer.error:
        return "model_error"
    if not q.gold:
        return "should_have_declined" if answer.answerable else "correct"
    named = answer.answerable and _states_the_answer(q, answer.text)
    if first_gold_rank(hits, q.gold) is None:
        # Search failed, and declining is the safe outcome. When the answer names the right function
        # anyway, it came from the model's training or from a related document.
        if not answer.answerable:
            return "missed_and_declined"
        return "missed_but_named_it" if named else "missed_and_guessed"
    if not answer.answerable:
        return "declined_with_evidence"
    if not named:
        return "wrong_answer"
    return "correct" if any(c in q.gold for c in answer.citations) else "uncited_or_wrong_source"


def evaluate_answers(
    model: Generator,
    retriever: Retriever,
    chunks: list[Chunk],
    questions: list[Question],
    top_k: int,
    log=lambda _: None,
) -> list[dict]:
    rows = []
    for q in questions:
        started = time.perf_counter()
        hits = rank_documents(retriever, chunks, q.question, top_k)
        try:
            answer = answer_question(model, q.question, hits)
        except httpx.TimeoutException:  # one slow reply should not lose the whole run
            answer = Answer(answerable=False, error="Timed out")
        row = {
            "id": q.id, "type": q.type, "question": q.question,
            "label": label_answer(q, hits, answer), "answer": answer.text,
            "citations": answer.citations, "invalid_citations": answer.invalid_citations,
            "retrieved": [h.doc_id for h in hits],
            "seconds": round(time.perf_counter() - started, 2),
        }  # fmt: skip
        rows.append(row)
        log(f"{q.id} {row['label']:24} {row['seconds']:5.1f}s")
    return rows
