"""HTTP API. Start it with `uvicorn --factory rag_lab.api:create_app`."""

from collections.abc import Callable
from typing import Annotated

import httpx
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from rag_lab.answer import Generator, answer_question
from rag_lab.ollama import Ollama
from rag_lab.pipeline import DEFAULT_RETRIEVER, build_retrievers, load_chunks
from rag_lab.retrieve import Hit, Retriever, rank_documents
from rag_lab.text import Chunk


class Ask(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    top_k: int = Field(default=5, ge=1, le=10)


class Source(BaseModel):
    doc_id: str
    score: float
    text: str


def to_source(hit: Hit) -> Source:
    return Source(doc_id=hit.doc_id, score=hit.score, text=hit.text)


class AskResponse(BaseModel):
    answerable: bool
    answer: str
    citations: list[str]
    sources: list[Source]


class Service:
    """What the endpoints need: something to search with and something to write answers."""

    def __init__(self, chunks: list[Chunk], retriever: Retriever, generator: Generator):
        self.chunks, self.retriever, self.generator = chunks, retriever, generator

    def search(self, body: Ask) -> list[Hit]:
        return rank_documents(self.retriever, self.chunks, body.question, body.top_k)


def build_service() -> Service:
    chunks, ollama = load_chunks(), Ollama()
    return Service(chunks, build_retrievers(chunks, ollama)[DEFAULT_RETRIEVER], ollama)


def get_service(request: Request) -> Service:
    return request.app.state.service


Injected = Annotated[Service, Depends(get_service)]


def create_app(factory: Callable[[], Service] = build_service) -> FastAPI:
    app = FastAPI(title="Ask the Python standard library")
    app.state.service = factory()

    @app.exception_handler(httpx.HTTPError)
    async def model_server_down(request: Request, exc: httpx.HTTPError):
        # Say what is wrong without leaking internals to the caller.
        return JSONResponse({"detail": "The model server is unavailable."}, status_code=503)

    @app.get("/health")
    def health(service: Injected) -> dict:
        return {"status": "ok", "chunks": len(service.chunks)}

    @app.post("/search")
    def search(body: Ask, service: Injected) -> list[Source]:
        return [to_source(hit) for hit in service.search(body)]

    @app.post("/ask")
    def ask(body: Ask, service: Injected) -> AskResponse:
        hits = service.search(body)
        answer = answer_question(service.generator, body.question, hits)
        if answer.error:
            raise HTTPException(502, "The model returned an unusable answer. Try again.")
        return AskResponse(
            answerable=answer.answerable,
            answer=answer.text,
            citations=answer.citations,
            sources=[to_source(hit) for hit in hits],
        )

    return app
