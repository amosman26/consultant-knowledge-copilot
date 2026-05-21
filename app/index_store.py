from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import minmax_scale

from app.config import DEFAULT_EMBEDDING_MODEL, INDEX_DIR, INDEX_FILE


class HybridIndex:
    def __init__(self, embedding_model: str = DEFAULT_EMBEDDING_MODEL):
        self.embedding_model_name = embedding_model
        self.encoder = SentenceTransformer(embedding_model)
        self.docs: list[dict] = []
        self.texts: list[str] = []
        self.tokens: list[list[str]] = []
        self.bm25: BM25Okapi | None = None
        self.embeddings: np.ndarray | None = None

    def build(self, docs: list[dict]) -> None:
        self.docs = docs
        self.texts = [doc["text"] for doc in docs]
        self.tokens = [text.lower().split() for text in self.texts]
        self.bm25 = BM25Okapi(self.tokens)
        self.embeddings = self.encoder.encode(self.texts, normalize_embeddings=True)

    def _assert_ready(self) -> None:
        if self.bm25 is None or self.embeddings is None or not self.docs:
            raise RuntimeError("Index is empty. Run ingestion first.")

    def search(self, question: str, top_k: int = 6, alpha: float = 0.55) -> list[dict]:
        self._assert_ready()
        assert self.bm25 is not None
        assert self.embeddings is not None

        q_tokens = question.lower().split()
        bm25_scores = np.array(self.bm25.get_scores(q_tokens), dtype=float)
        q_emb = self.encoder.encode([question], normalize_embeddings=True)[0]
        vector_scores = self.embeddings @ q_emb

        if len(bm25_scores) > 1:
            bm25_scaled = minmax_scale(bm25_scores)
        else:
            bm25_scaled = np.ones_like(bm25_scores, dtype=float)

        if len(vector_scores) > 1:
            vector_scaled = minmax_scale(vector_scores)
        else:
            vector_scaled = np.ones_like(vector_scores, dtype=float)
        hybrid_scores = np.clip((1 - alpha) * bm25_scaled + alpha * vector_scaled, 0.0, 1.0)

        idx = np.argsort(hybrid_scores)[::-1][:top_k]
        results: list[dict] = []
        for i in idx:
            doc = self.docs[int(i)]
            results.append(
                {
                    "chunk_id": doc["chunk_id"],
                    "source": doc["source"],
                    "text": doc["text"],
                    "bm25": float(bm25_scores[i]),
                    "vector": float(vector_scores[i]),
                    "score": float(hybrid_scores[i]),
                }
            )
        return results

    def save(self, path: Path = INDEX_FILE) -> None:
        INDEX_DIR.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump(
                {
                    "embedding_model": self.embedding_model_name,
                    "docs": self.docs,
                    "embeddings": self.embeddings,
                },
                f,
            )

    @classmethod
    def load(cls, path: Path = INDEX_FILE) -> "HybridIndex":
        with path.open("rb") as f:
            payload = pickle.load(f)
        index = cls(embedding_model=payload["embedding_model"])
        index.docs = payload["docs"]
        index.texts = [doc["text"] for doc in index.docs]
        index.tokens = [text.lower().split() for text in index.texts]
        index.bm25 = BM25Okapi(index.tokens)
        index.embeddings = payload["embeddings"]
        return index
