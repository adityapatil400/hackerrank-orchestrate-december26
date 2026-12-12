"""Tests for Stage 4A modular RAG knowledge retrieval system."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from rag import (
    CampaignKnowledgeRetriever,
    ChromaVectorStore,
    DocumentChunker,
    DocumentLoader,
    EmbeddingManager,
    RagDocument,
)


@pytest.fixture(scope="module")
def shared_embedder() -> EmbeddingManager:
    """Reuse a single SentenceTransformer instance across module tests for speed."""
    return EmbeddingManager()


def test_document_loader_loads_briefs_guidelines_and_defs_safely(tmp_path) -> None:
    loader = DocumentLoader(dataset_dir="dataset", repo_root=".")
    briefs = loader.load_campaign_briefs()
    guidelines = loader.load_guidelines()
    mdefs = loader.load_measurement_definitions()

    assert len(briefs) == 30
    assert {b.campaign_id for b in briefs} == {f"campaign_{i:02d}" for i in range(1, 31)}
    assert len(guidelines) == 2
    assert all(g.campaign_id is None for g in guidelines)
    assert len(mdefs) > 0
    assert all(m.source_type == "measurement_definition" and m.campaign_id is not None for m in mdefs)

    # Missing directory handled safely
    empty_loader = DocumentLoader(dataset_dir=tmp_path, repo_root=tmp_path)
    assert empty_loader.load_all() == []


def test_chunking_preserves_metadata_and_deterministic_ids() -> None:
    loader = DocumentLoader(dataset_dir="dataset", repo_root=".")
    docs = loader.load_campaign_briefs()[:3]
    chunker = DocumentChunker(max_chars=400, overlap_chars=50)

    chunks_a = chunker.chunk_documents(docs)
    chunks_b = chunker.chunk_documents(docs)
    assert len(chunks_a) >= 3
    assert [c.chunk_id for c in chunks_a] == [c.chunk_id for c in chunks_b]
    for c in chunks_a:
        assert c.campaign_id is not None
        assert c.document_name.endswith(".md")
        assert c.source_type == "campaign_brief"
        meta = c.to_chroma_metadata()
        assert meta["chunk_id"] == c.chunk_id
        assert meta["campaign_id"] == c.campaign_id


def test_embedding_generation_and_empty_query_handling(shared_embedder: EmbeddingManager) -> None:
    assert shared_embedder.embed_texts([]) == []
    assert shared_embedder.embed_query("   ") == []

    vecs = shared_embedder.embed_texts(
        ["Starbucks app install order within 48 hours", "IKEA free wall-anchoring kit"]
    )
    assert len(vecs) == 2
    assert len(vecs[0]) == 384
    assert len(vecs[0]) == len(vecs[1])


def test_chromadb_insertion_retrieval_filtering_and_no_duplicates(
    shared_embedder: EmbeddingManager,
    tmp_path,
) -> None:
    store = ChromaVectorStore(
        collection_name="test_rag_collection",
        persist_directory=tmp_path / "chroma_db",
    )
    retriever = CampaignKnowledgeRetriever(
        loader=DocumentLoader(dataset_dir="dataset", repo_root="."),
        chunker=DocumentChunker(max_chars=650, overlap_chars=80),
        embedder=shared_embedder,
        vector_store=store,
    )

    count_1 = retriever.build_index(include_measurement_definitions=True)
    assert count_1 > 50

    # Re-indexing must be idempotent and never create duplicate chunks
    count_2 = retriever.build_index(include_measurement_definitions=True)
    assert count_2 == count_1

    # Empty query handled safely
    empty_res = retriever.retrieve("   ", campaign_id="campaign_03")
    assert empty_res.matches == []
    assert empty_res.total_indexed_chunks == count_1

    # Campaign metadata filtering: Starbucks (campaign_03) without globals
    res_sbux = retriever.retrieve(
        "first paid in-app order attribution window",
        campaign_id="campaign_03",
        top_k=3,
        include_global_guidelines=False,
    )
    assert len(res_sbux.matches) >= 1
    for m in res_sbux.matches:
        assert m.campaign_id == "campaign_03"
        assert m.document_name
        assert m.chunk_id.startswith("chunk_")
        assert m.source_type in {"campaign_brief", "measurement_definition"}

    # Semantic search across guidelines + campaign briefs
    res_guideline = retriever.retrieve(
        "video demo shown late timestamp segment CTA",
        campaign_id="campaign_03",
        top_k=5,
        include_global_guidelines=True,
    )
    assert any(m.source_type == "creative_guideline" for m in res_guideline.matches)


def test_rag_module_is_independent_of_optimizer_and_validator() -> None:
    rag_dir = Path("code/rag")
    for py_file in rag_dir.glob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("tools.optimizer")
                assert not node.module.startswith("tools.validator")
                assert not node.module.startswith("tools.confidence_engine")
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    assert "optimizer" not in alias.name
                    assert "validator" not in alias.name


def test_rag_temporal_safety_measurement_definitions_vs_as_of(
    shared_embedder: EmbeddingManager,
    tmp_path,
) -> None:
    """Ensure measurement_definitions preserve reported_on and respect as_of without hiding briefs/guidelines."""
    store = ChromaVectorStore(
        collection_name="test_rag_temporal",
        persist_directory=tmp_path / "chroma_temporal",
    )
    loader = DocumentLoader(dataset_dir="dataset", repo_root=".")
    chunker = DocumentChunker(max_chars=650, overlap_chars=80)
    retriever = CampaignKnowledgeRetriever(
        loader=loader,
        chunker=chunker,
        embedder=shared_embedder,
        vector_store=store,
    )

    count_1 = retriever.build_index(include_measurement_definitions=True)
    # Also index a synthetic measurement_definition with missing reported_on to verify safe handling
    missing_date_doc = RagDocument(
        document_id="measurement_defs::campaign_01::missing_date",
        document_name="campaign_01_missing_date.md",
        source_type="measurement_definition",
        campaign_id="campaign_01",
        reported_on=None,
        file_path="synthetic",
        content="Undated draft measurement definition for wall anchoring kit.",
    )
    missing_chunks = chunker.chunk_document(missing_date_doc)
    store.upsert_chunks(missing_chunks, shared_embedder.embed_texts([c.text for c in missing_chunks]))
    assert store.count() == count_1 + len(missing_chunks)

    # 1. At early as_of="2026-01-27" for campaign_01:
    #    - 2026-01-26 definition is retrievable
    #    - 2026-01-29 / 2026-01-30 definitions are NOT retrievable
    #    - missing-date measurement_definition is safely excluded when as_of is supplied
    res_early = retriever.retrieve(
        "Operational dashboard export rolling 14-day signed seven-day reconciliation dresser model",
        campaign_id="campaign_01",
        as_of="2026-01-27",
        top_k=10,
        source_type="measurement_definition",
        include_global_guidelines=False,
    )
    assert len(res_early.matches) >= 1
    for m in res_early.matches:
        assert m.reported_on is not None
        assert m.reported_on <= "2026-01-27"
        assert "Operational dashboard export" not in m.text
        assert "Undated draft measurement definition" not in m.text

    # 2. At later as_of="2026-01-30", the 2026-01-29 / 2026-01-30 records ARE still in the index and retrievable
    res_late = retriever.retrieve(
        "Operational dashboard export rolling 14-day request submissions",
        campaign_id="campaign_01",
        as_of="2026-01-30",
        top_k=10,
        source_type="measurement_definition",
        include_global_guidelines=False,
    )
    assert any("Operational dashboard export" in m.text for m in res_late.matches)

    # 3. Without as_of, even the undated synthetic record does not crash retrieval
    res_no_cutoff = retriever.retrieve(
        "Undated draft measurement definition",
        campaign_id="campaign_01",
        as_of=None,
        top_k=5,
        source_type="measurement_definition",
        include_global_guidelines=False,
    )
    assert any("Undated draft measurement definition" in m.text for m in res_no_cutoff.matches)

    # 4. Campaign briefs and global creative guidelines remain retrievable even with an early as_of
    res_brief = retriever.retrieve(
        "IKEA wall-anchoring kit fulfillment log",
        campaign_id="campaign_01",
        as_of="2025-01-01",
        top_k=3,
        source_type="campaign_brief",
        include_global_guidelines=False,
    )
    assert len(res_brief.matches) >= 1
    assert all(m.source_type == "campaign_brief" and m.campaign_id == "campaign_01" for m in res_brief.matches)

    res_guide = retriever.retrieve(
        "video demo timestamp segment creative guideline",
        campaign_id="campaign_01",
        as_of="2025-01-01",
        top_k=3,
        source_type="creative_guideline",
        include_global_guidelines=True,
    )
    assert len(res_guide.matches) >= 1
    assert all(m.source_type == "creative_guideline" for m in res_guide.matches)

    # 5. Re-running build_index remains idempotent (missing_date_doc excluded from count comparison,
    #    calling build_index again keeps total store count identical).
    before = store.count()
    after = retriever.build_index(include_measurement_definitions=True)
    assert after == before
