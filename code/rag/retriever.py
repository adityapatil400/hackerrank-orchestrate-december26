"""High-level CampaignKnowledgeRetriever orchestrating load, chunk, embed, and search."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field

from rag.chunking import DocumentChunker, RagChunk
from rag.document_loader import DocumentLoader
from rag.embedding_manager import EmbeddingManager
from rag.vector_store import ChromaVectorStore, VectorSearchMatch


class RetrievalResult(BaseModel):
    """Structured RAG retrieval output with full chunk and source attribution."""

    query: str
    campaign_id: str | None = None
    as_of: str | None = None
    total_indexed_chunks: int
    matches: list[VectorSearchMatch] = Field(default_factory=list)


class CampaignKnowledgeRetriever:
    """Modular RAG retriever independent of deterministic metrics, optimizer, and validator."""

    def __init__(
        self,
        *,
        loader: DocumentLoader | None = None,
        chunker: DocumentChunker | None = None,
        embedder: EmbeddingManager | None = None,
        vector_store: ChromaVectorStore | None = None,
    ) -> None:
        self.loader = loader or DocumentLoader()
        self.chunker = chunker or DocumentChunker()
        self.embedder = embedder or EmbeddingManager()
        self.vector_store = vector_store or ChromaVectorStore()

    def build_index(self, include_measurement_definitions: bool = True) -> int:
        """Load, chunk, embed, and idempotently upsert repository knowledge into ChromaDB."""
        docs = self.loader.load_all(include_measurement_definitions=include_measurement_definitions)
        chunks: list[RagChunk] = self.chunker.chunk_documents(docs)
        if not chunks:
            return 0
        embeddings = self.embedder.embed_texts([c.text for c in chunks])
        self.vector_store.upsert_chunks(chunks, embeddings)
        return self.vector_store.count()

    def retrieve(
        self,
        query: str,
        *,
        campaign_id: str | None = None,
        as_of: str | None = None,
        top_k: int = 5,
        include_global_guidelines: bool = True,
        source_type: str | None = None,
        query_embedding: list[float] | None = None,
    ) -> RetrievalResult:
        """Retrieve relevant knowledge chunks safely, enforcing optional as_of cutoff."""
        total = self.vector_store.count()
        q_clean = query.strip()
        if not q_clean or total == 0 or top_k <= 0:
            return RetrievalResult(
                query=query,
                campaign_id=campaign_id,
                as_of=as_of,
                total_indexed_chunks=total,
                matches=[],
            )

        q_vec = (
            list(query_embedding)
            if query_embedding is not None
            else self.embedder.embed_query(q_clean)
        )
        matches = self.vector_store.query(
            query_embedding=q_vec,
            top_k=top_k,
            campaign_id=campaign_id,
            include_global_guidelines=include_global_guidelines,
            source_type=source_type,
            as_of=as_of,
        )
        return RetrievalResult(
            query=query,
            campaign_id=campaign_id,
            as_of=as_of,
            total_indexed_chunks=total,
            matches=matches,
        )

    @classmethod
    def from_paths(
        cls,
        *,
        dataset_dir: str | Path = "dataset",
        repo_root: str | Path = ".",
        collection_name: str = ChromaVectorStore.DEFAULT_COLLECTION,
        persist_directory: str | Path | None = None,
        model_name: str = EmbeddingManager.DEFAULT_MODEL_NAME,
    ) -> "CampaignKnowledgeRetriever":
        """Convenience factory constructing a fully wired CampaignKnowledgeRetriever."""
        return cls(
            loader=DocumentLoader(dataset_dir=dataset_dir, repo_root=repo_root),
            chunker=DocumentChunker(),
            embedder=EmbeddingManager(model_name=model_name),
            vector_store=ChromaVectorStore(
                collection_name=collection_name,
                persist_directory=persist_directory,
            ),
        )
