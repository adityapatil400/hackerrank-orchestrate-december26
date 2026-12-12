"""Sentence Transformers embedding manager for GrowthOrbit AI RAG."""

from __future__ import annotations

from typing import Sequence


class EmbeddingManager:
    """Generates normalized dense embeddings using SentenceTransformers."""

    DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

    def __init__(self, model_name: str = DEFAULT_MODEL_NAME) -> None:
        self.model_name = model_name
        self._model = None

    def _get_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a sequence of document strings into float vectors."""
        cleaned = [t.strip() for t in texts]
        if not cleaned:
            return []
        model = self._get_model()
        vectors = model.encode(cleaned, normalize_embeddings=True, show_progress_bar=False)
        return [vec.tolist() for vec in vectors]

    def embed_query(self, query: str) -> list[float]:
        """Embed a single search query; returns [] for empty queries."""
        q = query.strip()
        if not q:
            return []
        return self.embed_texts([q])[0]
