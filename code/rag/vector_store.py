"""ChromaDB vector store wrapper with idempotent upsert and metadata filtering."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import chromadb
from pydantic import BaseModel

from rag.chunking import RagChunk


class VectorSearchMatch(BaseModel):
    """Single vector search result returned by ChromaVectorStore."""

    chunk_id: str
    document_name: str
    source_type: str
    campaign_id: str | None = None
    reported_on: str | None = None
    section_title: str = ""
    chunk_index: int
    text: str
    distance: float


class ChromaVectorStore:
    """Manages a ChromaDB collection with duplicate-free upsert and campaign filtering."""

    DEFAULT_COLLECTION = "growthorbit_campaign_knowledge"

    def __init__(
        self,
        collection_name: str = DEFAULT_COLLECTION,
        persist_directory: str | Path | None = None,
    ) -> None:
        self.collection_name = collection_name
        self.persist_directory = str(persist_directory) if persist_directory is not None else None
        if self.persist_directory is not None:
            Path(self.persist_directory).mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=self.persist_directory)
        else:
            self._client = chromadb.EphemeralClient()

        try:
            self._collection = self._client.get_or_create_collection(
                name=self.collection_name,
                configuration={
                    "hnsw": {
                        "space": "cosine",
                        "ef_search": 1000,
                        "ef_construction": 200,
                    }
                },
            )
        except TypeError:
            self._collection = self._client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )

    def count(self) -> int:
        """Return total number of stored chunks."""
        return int(self._collection.count())

    def upsert_chunks(self, chunks: list[RagChunk], embeddings: list[list[float]]) -> int:
        """Idempotently insert or update chunks keyed by deterministic chunk_id."""
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have identical lengths.")
        if not chunks:
            return 0

        ids = [c.chunk_id for c in chunks]
        docs = [c.text for c in chunks]
        metas = [c.to_chroma_metadata() for c in chunks]
        self._collection.upsert(
            ids=ids,
            documents=docs,
            embeddings=embeddings,
            metadatas=metas,
        )
        return len(chunks)

    def query(
        self,
        *,
        query_embedding: list[float],
        top_k: int = 5,
        campaign_id: str | None = None,
        include_global_guidelines: bool = True,
        source_type: str | None = None,
        as_of: str | None = None,
    ) -> list[VectorSearchMatch]:
        """Query ChromaDB with optional campaign_id, source_type, and as_of cutoff filters."""
        if not query_embedding or top_k <= 0 or self.count() == 0:
            return []

        as_of_int: int | None = None
        if as_of is not None:
            parsed_as_of = date.fromisoformat(as_of.strip())
            as_of_int = int(parsed_as_of.strftime("%Y%m%d"))

        where_clauses: list[dict[str, Any]] = []
        if campaign_id is not None:
            if include_global_guidelines:
                where_clauses.append({"campaign_id": {"$in": [campaign_id, ""]}})
            else:
                where_clauses.append({"campaign_id": campaign_id})
        if source_type is not None:
            where_clauses.append({"source_type": source_type})
        if as_of_int is not None:
            where_clauses.append(
                {
                    "$or": [
                        {"source_type": {"$in": ["campaign_brief", "creative_guideline"]}},
                        {
                            "$and": [
                                {"source_type": "measurement_definition"},
                                {"reported_on_int": {"$gt": 0}},
                                {"reported_on_int": {"$lte": as_of_int}},
                            ]
                        },
                    ]
                }
            )

        where: dict[str, Any] | None = None
        if len(where_clauses) == 1:
            where = where_clauses[0]
        elif len(where_clauses) > 1:
            where = {"$and": where_clauses}

        # Oversample slightly when metadata filters are active so HNSW recall stays reliable.
        fetch_k = min(max(top_k * 5, 50), self.count()) if where is not None else min(top_k, self.count())
        raw = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=fetch_k,
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        ids = raw.get("ids", [[]])[0]
        docs = raw.get("documents", [[]])[0]
        metas = raw.get("metadatas", [[]])[0]
        dists = raw.get("distances", [[]])[0]

        matches: list[VectorSearchMatch] = []
        for cid, doc, meta, dist in zip(ids, docs, metas, dists):
            raw_camp = str(meta.get("campaign_id", ""))
            raw_rep = str(meta.get("reported_on", "")).strip()
            stype = str(meta.get("source_type", ""))
            # Defensive Python-side temporal check on measurement_definition chunks.
            if as_of is not None and stype == "measurement_definition":
                if not raw_rep or raw_rep > as_of.strip():
                    continue
            matches.append(
                VectorSearchMatch(
                    chunk_id=str(cid),
                    document_name=str(meta.get("document_name", "")),
                    source_type=stype,
                    campaign_id=raw_camp if raw_camp else None,
                    reported_on=raw_rep if raw_rep else None,
                    section_title=str(meta.get("section_title", "")),
                    chunk_index=int(meta.get("chunk_index", 0)),
                    text=str(doc),
                    distance=float(dist),
                )
            )
        return matches[:top_k]
