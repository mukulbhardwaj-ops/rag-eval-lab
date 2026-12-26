import json

import httpx
import numpy as np
import pytest

from rag_lab.answer import Answer, answer_question
from rag_lab.evaluate import (
    Question,
    bootstrap_difference,
    evaluate_answers,
    hit_rate,
    label_answer,
    mrr,
)
from rag_lab.retrieve import Hit
from rag_lab.text import Chunk

HITS = [Hit("shutil.rmtree", 1.0, "Recursively delete"), Hit("os.remove", 0.5, "Remove a file")]


class FakeModel:
    def __init__(self, reply):
        self.reply = reply if isinstance(reply, str) else json.dumps(reply)
        self.prompt = ""

    def generate_json(self, system, user, schema):
        self.prompt = user
        return self.reply


def test_citations_are_mapped_to_documents_and_checked():
    model = FakeModel({"answerable": True, "answer": "Use rmtree.", "citations": [1, 1, 9]})
    answer = answer_question(model, "q", HITS)
    assert answer.citations == ["shutil.rmtree"] and answer.invalid_citations == 1
    assert "[1] Recursively delete" in model.prompt


@pytest.mark.parametrize("reply", ["not json", "[]", {"answer": "x"}])
def test_broken_model_output_is_reported(reply):
    assert answer_question(FakeModel(reply), "q", HITS).error


def test_nothing_retrieved_means_no_model_call():
    assert answer_question(None, "q", []) == Answer(answerable=False)


Q = Question("q", "test", "paraphrase", "Delete a folder?", ["shutil.rmtree"])
NO_ANSWER = Question("u", "test", "unanswerable", "Capital of France?")


@pytest.mark.parametrize(("question", "hits", "answer", "label"), [
    (Q, HITS, Answer(True, "Use shutil.rmtree.", ["shutil.rmtree"]), "correct"),
    (Q, HITS, Answer(True, "Use shutil.rmtree.", ["os.remove"]), "uncited_or_wrong_source"),
    (Q, HITS, Answer(True, "Use os.remove.", ["os.remove"]), "wrong_answer"),
    (Q, HITS, Answer(False), "declined_with_evidence"),
    (Q, HITS[1:], Answer(False), "missed_and_declined"),
    (Q, HITS[1:], Answer(True, "Use os.remove.", ["os.remove"]), "missed_and_guessed"),
    (Q, HITS[1:], Answer(True, "Use shutil.rmtree.", ["os.remove"]), "missed_but_named_it"),
    (NO_ANSWER, HITS, Answer(False), "correct"),
    (NO_ANSWER, HITS, Answer(True, "Paris"), "should_have_declined"),
    (Q, HITS, Answer(False, error="bad"), "model_error"),
])  # fmt: skip
def test_failures_are_blamed_on_the_right_stage(question, hits, answer, label):
    assert label_answer(question, hits, answer) == label


def test_a_timeout_counts_as_a_failure_and_does_not_stop_the_run():
    class SlowModel:
        def generate_json(self, system, user, schema):
            raise httpx.ReadTimeout("too slow")

    class FirstChunk:
        def scores(self, query):
            return np.array([1.0])

    chunks = [Chunk("shutil.rmtree", "Recursively delete")]
    results = evaluate_answers(SlowModel(), FirstChunk(), chunks, [Q, NO_ANSWER], top_k=1)
    assert [r["label"] for r in results] == ["model_error", "model_error"]


def rows(*ranks):
    return [{"id": i, "rank": r} for i, r in enumerate(ranks)]


def test_metrics():
    assert hit_rate(rows(1, 6, None, 2), 5) == 0.5
    assert mrr(rows(1, 2, None, 4)) == pytest.approx(1.75 / 4)


def test_bootstrap():
    difference, low, high = bootstrap_difference(rows(*[None] * 20), rows(*[1] * 10, *[None] * 10))
    assert difference == 0.5 and 0.2 < low < 0.5 < high < 0.8
