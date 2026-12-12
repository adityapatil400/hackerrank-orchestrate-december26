"""Modular RAG knowledge retrieval package for GrowthOrbit AI (Stage 4A)."""

from rag.chunking import DocumentChunker, RagChunk
from rag.document_loader import DocumentLoader, RagDocument
from rag.embedding_manager import EmbeddingManager
from rag.retriever import CampaignKnowledgeRetriever, RetrievalResult
from rag.vector_store import ChromaVectorStore, VectorSearchMatch

__all__ = [
    "CampaignKnowledgeRetriever",
    "ChromaVectorStore",
    "DocumentChunker",
    "DocumentLoader",
    "EmbeddingManager",
    "RagChunk",
    "RagDocument",
    "RetrievalResult",
    "VectorSearchMatch",
]
