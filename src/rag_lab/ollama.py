"""The only file that talks to a model server."""

import hashlib
import os
from pathlib import Path

import httpx
import numpy as np

BATCH = 32


class Ollama:
    def __init__(
        self,
        chat_model: str = "qwen3:4b",
        embed_model: str = "nomic-embed-text",
        host: str | None = None,
    ):
        self.chat_model = chat_model
        self.embed_model = embed_model
        url = host or os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
        self._http = httpx.Client(base_url=url, timeout=180)

    def _post(self, path: str, body: dict) -> dict:
        response = self._http.post(path, json=body)
        response.raise_for_status()
        return response.json()

    def _embed(self, texts: list[str]) -> np.ndarray:
        data = self._post("/api/embed", {"model": self.embed_model, "input": texts})
        vectors = np.array(data["embeddings"], dtype=np.float32)
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    # nomic-embed-text was trained with these prefixes; leaving them out hurts retrieval.
    def embed_query(self, query: str) -> np.ndarray:
        return self._embed([f"search_query: {query}"])[0]

    def embed_documents(self, texts: list[str], cache_dir: Path) -> np.ndarray:
        """Embed all texts, reusing a cached matrix when neither texts nor model changed."""
        key = hashlib.sha256("\0".join([self.embed_model, *texts]).encode()).hexdigest()[:16]
        cache = cache_dir / f"embeddings-{key}.npy"
        if cache.exists():
            return np.load(cache)
        batches = [
            self._embed([f"search_document: {t}" for t in texts[i : i + BATCH]])
            for i in range(0, len(texts), BATCH)
        ]
        vectors = np.vstack(batches)
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.save(cache, vectors)
        return vectors

    def generate_json(self, system: str, user: str, schema: dict) -> str:
        data = self._post("/api/chat", {
            "model": self.chat_model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "think": False,
            "format": schema,
            "keep_alive": "15m",
            "options": {"temperature": 0, "seed": 7, "num_ctx": 8192, "num_predict": 500},
        })  # fmt: skip
        return data["message"]["content"]
