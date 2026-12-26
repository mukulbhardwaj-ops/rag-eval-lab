import json

import httpx
import pytest
from fastapi.testclient import TestClient

from rag_lab.api import Service, create_app
from rag_lab.retrieve import BM25
from rag_lab.text import Chunk, code_aware_tokens

CHUNKS = [Chunk("shutil.rmtree", "shutil.rmtree Recursively delete a directory tree"),
          Chunk("math.gcd", "math.gcd Greatest common divisor"),
          Chunk("os.walk", "os.walk Directory tree generator")]  # fmt: skip


class Generator:
    def __init__(self, result):
        self.result = result

    def generate_json(self, *_):
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def client(result=""):
    service = Service(CHUNKS, BM25(CHUNKS, code_aware_tokens), Generator(result))
    return TestClient(create_app(lambda: service))


def test_health():
    assert client().get("/health").json() == {"status": "ok", "chunks": 3}


def test_search():
    body = client().post("/search", json={"question": "delete a directory", "top_k": 1}).json()
    assert [s["doc_id"] for s in body] == ["shutil.rmtree"]


def test_ask_returns_answer_with_sources():
    reply = json.dumps({"answerable": True, "answer": "Use shutil.rmtree.", "citations": [1]})
    body = client(reply).post("/ask", json={"question": "delete a directory"}).json()
    assert body["answer"] == "Use shutil.rmtree." and body["citations"] == ["shutil.rmtree"]
    assert body["sources"][0]["doc_id"] == "shutil.rmtree"


@pytest.mark.parametrize("bad", [{}, {"question": "x"}, {"question": "valid", "top_k": 99}])
def test_invalid_requests_are_rejected(bad):
    assert client().post("/ask", json=bad).status_code == 422


def test_model_problems_become_clear_errors():
    question = {"question": "delete a directory"}
    down = client(httpx.ConnectError("secret-host refused")).post("/ask", json=question)
    assert down.status_code == 503 and "secret-host" not in down.text
    assert client("garbage").post("/ask", json=question).status_code == 502
