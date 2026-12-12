"""Tests for Stage 4B optional Redis caching layer."""

from __future__ import annotations

import time

import fakeredis
import pytest
from redis.exceptions import ConnectionError as RedisConnectionError

from cache import (
    MAX_TTL_SECONDS,
    CacheKeyBuilder,
    CachePolicyTTL,
    CreativeDescriptorCacheModel,
    EmbeddingCacheModel,
    GrowthOrbitCacheService,
    RedisConfig,
    RedisManager,
)
from rag import (
    CampaignKnowledgeRetriever,
    ChromaVectorStore,
    DocumentChunker,
    DocumentLoader,
    EmbeddingManager,
)
from tools.brief_retriever import BriefRetriever


class _FailingRedisClient:
    """Simulates a disconnected or failing Redis server."""

    def ping(self):
        raise RedisConnectionError("Redis server unreachable")

    def get(self, key: str):
        raise RedisConnectionError("Redis server unreachable")

    def set(self, key: str, value: str, ex: int | None = None):
        raise RedisConnectionError("Redis server unreachable")

    def delete(self, key: str):
        raise RedisConnectionError("Redis server unreachable")

    def ttl(self, key: str):
        raise RedisConnectionError("Redis server unreachable")


def test_redis_manager_set_get_miss_invalid_json_and_ttl_expiry() -> None:
    fake = fakeredis.FakeRedis(decode_responses=True)
    mgr = RedisManager(config=RedisConfig(default_ttl_seconds=60), client=fake)

    assert mgr.health_check() is True
    assert mgr.get_json("missing_key") is None

    # Set and get JSON
    assert mgr.set_json("k1", {"hello": "world", "n": 42}, ttl_seconds=10) is True
    assert mgr.get_json("k1") == {"hello": "world", "n": 42}
    rem_ttl = mgr.ttl("k1")
    assert rem_ttl is not None and 1 <= rem_ttl <= 10

    # Permanent TTL disallowed
    with pytest.raises(ValueError, match="positive"):
        mgr.set_json("k_perm", {"a": 1}, ttl_seconds=0)

    # Invalid JSON and corrupted Pydantic payload return None safely
    fake.set("bad_json", "{not valid json", ex=30)
    assert mgr.get_json("bad_json") is None
    fake.set("bad_schema", '{"ad_id":"ad_1"}', ex=30)
    assert mgr.get_json("bad_schema", model_cls=CreativeDescriptorCacheModel) is None

    # TTL expiration behavior
    assert mgr.set_json("short_key", {"temp": True}, ttl_seconds=1) is True
    assert mgr.get_json("short_key") == {"temp": True}
    time.sleep(1.15)
    assert mgr.get_json("short_key") is None


def test_redis_manager_connection_failure_and_disabled_fallback() -> None:
    failing_mgr = RedisManager(client=_FailingRedisClient())
    assert failing_mgr.health_check() is False
    assert failing_mgr.get_json("anything") is None
    assert failing_mgr.set_json("anything", {"a": 1}, ttl_seconds=30) is False
    assert failing_mgr.delete("anything") is False
    assert failing_mgr.ttl("anything") is None

    disabled_mgr = RedisManager(config=RedisConfig(enabled=False), client=fakeredis.FakeRedis())
    assert disabled_mgr.health_check() is False
    assert disabled_mgr.set_json("k", {"a": 1}) is False
    assert disabled_mgr.get_json("k") is None


def test_cache_key_uniqueness_campaign_isolation_and_as_of_isolation() -> None:
    kb = CacheKeyBuilder()

    # Different as_of dates must produce distinct RAG and request-parse keys
    rag_early = kb.rag_retrieval_key(
        query="kit fulfillment",
        campaign_id="campaign_01",
        as_of="2026-01-27",
        top_k=5,
        include_global_guidelines=True,
        source_type=None,
        embedding_model="all-MiniLM-L6-v2",
    )
    rag_late = kb.rag_retrieval_key(
        query="kit fulfillment",
        campaign_id="campaign_01",
        as_of="2026-01-30",
        top_k=5,
        include_global_guidelines=True,
        source_type=None,
        embedding_model="all-MiniLM-L6-v2",
    )
    assert rag_early != rag_late

    # Different campaigns must produce distinct keys
    rag_c2 = kb.rag_retrieval_key(
        query="kit fulfillment",
        campaign_id="campaign_02",
        as_of="2026-01-27",
        top_k=5,
        include_global_guidelines=True,
        source_type=None,
        embedding_model="all-MiniLM-L6-v2",
    )
    assert rag_early != rag_c2

    # Different embedding/model/prompt versions must produce distinct keys
    emb_v1 = kb.embedding_key(text="hello", model_name="model-a")
    emb_v2 = kb.embedding_key(text="hello", model_name="model-b")
    assert emb_v1 != emb_v2

    cr_v1 = kb.creative_descriptor_key(ad_id="ad_1", media_path="a.jpg", model_name="gemini", prompt_version="v1")
    cr_v2 = kb.creative_descriptor_key(ad_id="ad_1", media_path="a.jpg", model_name="gemini", prompt_version="v2")
    assert cr_v1 != cr_v2

    rp_early = kb.request_parse_key(
        case_id="case_01", campaign_id="campaign_03", as_of="2026-06-05", question="Q"
    )
    rp_late = kb.request_parse_key(
        case_id="case_01", campaign_id="campaign_03", as_of="2026-06-06", question="Q"
    )
    assert rp_early != rp_late


def test_cache_service_use_cases_and_graceful_fallback(tmp_path) -> None:
    fake = fakeredis.FakeRedis(decode_responses=True)
    svc = GrowthOrbitCacheService(
        redis_manager=RedisManager(client=fake),
        ttl_policy=CachePolicyTTL(rag_ttl_seconds=120, brief_ttl_seconds=120),
    )

    # 1. Campaign brief caching
    briefs = BriefRetriever("dataset/campaign_briefs")
    b1 = svc.get_or_load_brief(briefs, "campaign_03")
    b2 = svc.get_or_load_brief(briefs, "campaign_03")
    assert b1 == b2
    assert svc.telemetry.misses == 1
    assert svc.telemetry.hits == 1

    # 2. Request directive parsing caching
    d1 = svc.get_or_parse_directives(
        case_id="case_82",
        campaign_id="campaign_29",
        as_of="2026-10-06",
        question="The shared cap covers ad_135 and ad_136 together. The shared cap published and effective on 2026-10-05 is $110.",
    )
    d2 = svc.get_or_parse_directives(
        case_id="case_82",
        campaign_id="campaign_29",
        as_of="2026-10-06",
        question="The shared cap covers ad_135 and ad_136 together. The shared cap published and effective on 2026-10-05 is $110.",
    )
    assert d1 == d2
    assert d1.shared_cap is not None and d1.shared_cap.max_spend_usd == 110.0
    assert svc.telemetry.hits == 2

    # 3. Creative descriptor caching
    desc = CreativeDescriptorCacheModel(
        ad_id="ad_13",
        media_path="media/starbucks/scheduled-pickup-1094349916323568.mp4",
        model_name="gemini-2.5-flash",
        prompt_version="vision_v1",
        visual_summary="Phone screen showing Starbucks mobile order-ahead pickup selector.",
        key_timestamps=["00:03-00:04"],
    )
    assert svc.set_creative_descriptor(desc) is True
    got_desc = svc.get_creative_descriptor(
        ad_id="ad_13",
        media_path=desc.media_path,
        model_name="gemini-2.5-flash",
        prompt_version="vision_v1",
    )
    assert got_desc == desc

    # 4. RAG + embedding caching + graceful fallback when Redis dies
    embedder = EmbeddingManager()
    store = ChromaVectorStore(
        collection_name="test_cache_rag",
        persist_directory=tmp_path / "chroma_cache",
    )
    retriever = CampaignKnowledgeRetriever(
        loader=DocumentLoader(dataset_dir="dataset", repo_root="."),
        chunker=DocumentChunker(max_chars=650, overlap_chars=80),
        embedder=embedder,
        vector_store=store,
    )
    retriever.build_index(include_measurement_definitions=True)

    r1 = svc.get_or_retrieve_rag(
        retriever,
        "Starbucks app order attribution window",
        campaign_id="campaign_03",
        as_of="2026-06-05",
        top_k=3,
    )
    r2 = svc.get_or_retrieve_rag(
        retriever,
        "Starbucks app order attribution window",
        campaign_id="campaign_03",
        as_of="2026-06-05",
        top_k=3,
    )
    assert len(r1.matches) >= 1
    assert r1 == r2

    v1 = svc.get_or_embed_query(embedder, "Starbucks mobile order")
    v2 = svc.get_or_embed_query(embedder, "Starbucks mobile order")
    assert v1 == v2 and len(v1) == 384

    # Now switch to failing Redis and verify full graceful fallback to SQLite/ChromaDB/Python
    fallback_svc = GrowthOrbitCacheService(redis_manager=RedisManager(client=_FailingRedisClient()))
    b_fb = fallback_svc.get_or_load_brief(briefs, "campaign_03")
    r_fb = fallback_svc.get_or_retrieve_rag(
        retriever,
        "Starbucks app order attribution window",
        campaign_id="campaign_03",
        as_of="2026-06-05",
        top_k=3,
    )
    v_fb = fallback_svc.get_or_embed_query(embedder, "Starbucks mobile order")
    assert b_fb == b1
    assert len(r_fb.matches) == len(r1.matches)
    assert v_fb == v1
    assert fallback_svc.telemetry.fallbacks >= 3


class _CountingEmbeddingManager(EmbeddingManager):
    """Wraps EmbeddingManager to count actual embed_query invocations."""

    def __init__(self, base: EmbeddingManager) -> None:
        super().__init__(model_name=base.model_name)
        self._base = base
        self.embed_calls: list[str] = []

    def embed_texts(self, texts):
        return self._base.embed_texts(texts)

    def embed_query(self, query: str) -> list[float]:
        self.embed_calls.append(query)
        return self._base.embed_query(query)


def test_rag_retrieval_reuses_cached_query_embedding_and_preserves_filters(tmp_path) -> None:
    fake = fakeredis.FakeRedis(decode_responses=True)
    svc = GrowthOrbitCacheService(
        redis_manager=RedisManager(client=fake),
        ttl_policy=CachePolicyTTL(rag_ttl_seconds=120, embedding_ttl_seconds=120),
    )

    base_embedder = EmbeddingManager()
    counting_embedder = _CountingEmbeddingManager(base_embedder)
    store = ChromaVectorStore(
        collection_name="test_rag_emb_reuse",
        persist_directory=tmp_path / "chroma_emb_reuse",
    )
    retriever = CampaignKnowledgeRetriever(
        loader=DocumentLoader(dataset_dir="dataset", repo_root="."),
        chunker=DocumentChunker(max_chars=650, overlap_chars=80),
        embedder=counting_embedder,
        vector_store=store,
    )
    retriever.build_index(include_measurement_definitions=True)

    query = "Operational dashboard export rolling 14-day measurement definition"

    # First RAG retrieval (campaign_01, early as_of): generates query embedding once.
    r_early = svc.get_or_retrieve_rag(
        retriever,
        query,
        campaign_id="campaign_01",
        as_of="2026-01-27",
        top_k=5,
        source_type="measurement_definition",
        include_global_guidelines=False,
    )
    assert len(counting_embedder.embed_calls) == 1
    assert all(m.campaign_id == "campaign_01" for m in r_early.matches)
    assert all(m.reported_on is not None and m.reported_on <= "2026-01-27" for m in r_early.matches)

    # Second RAG retrieval with different as_of (cache miss on RAG key, HIT on embedding cache).
    r_late = svc.get_or_retrieve_rag(
        retriever,
        query,
        campaign_id="campaign_01",
        as_of="2026-01-30",
        top_k=5,
        source_type="measurement_definition",
        include_global_guidelines=False,
    )
    assert len(counting_embedder.embed_calls) == 1  # Cached embedding reused!
    assert any("Operational dashboard export" in m.text for m in r_late.matches)
    assert all(m.campaign_id == "campaign_01" for m in r_late.matches)

    # Third RAG retrieval with different campaign_id (cache miss on RAG key, HIT on embedding cache).
    r_other_campaign = svc.get_or_retrieve_rag(
        retriever,
        query,
        campaign_id="campaign_03",
        as_of="2026-06-05",
        top_k=4,
        include_global_guidelines=True,
    )
    assert len(counting_embedder.embed_calls) == 1  # Still reused!
    assert len(r_other_campaign.matches) >= 1
    assert all(m.campaign_id in {"campaign_03", None} for m in r_other_campaign.matches)

    # Verify ChromaDB retrieval behavior and ranking match uncached direct execution identically.
    direct = retriever.retrieve(
        query,
        campaign_id="campaign_01",
        as_of="2026-01-30",
        top_k=5,
        source_type="measurement_definition",
        include_global_guidelines=False,
    )
    assert [m.chunk_id for m in r_late.matches] == [m.chunk_id for m in direct.matches]
    assert [pytest.approx(m.distance, abs=1e-6) for m in r_late.matches] == [
        m.distance for m in direct.matches
    ]

    # Verify Redis failure still falls back gracefully through live embedding & ChromaDB.
    fallback_svc = GrowthOrbitCacheService(redis_manager=RedisManager(client=_FailingRedisClient()))
    r_fb = fallback_svc.get_or_retrieve_rag(
        retriever,
        query,
        campaign_id="campaign_01",
        as_of="2026-01-30",
        top_k=5,
        source_type="measurement_definition",
        include_global_guidelines=False,
    )
    assert [m.chunk_id for m in r_fb.matches] == [m.chunk_id for m in direct.matches]
    assert fallback_svc.telemetry.fallbacks >= 2


def test_audit_ttl_bounds_invalid_pydantic_incomplete_results_and_no_allocation_cache(tmp_path) -> None:
    fake = fakeredis.FakeRedis(decode_responses=True)
    mgr = RedisManager(client=fake)
    svc = GrowthOrbitCacheService(redis_manager=mgr)

    # 1. TTLs must be strictly positive AND bounded (<= MAX_TTL_SECONDS).
    with pytest.raises(ValueError):
        mgr.set_json("too_large", {"a": 1}, ttl_seconds=MAX_TTL_SECONDS + 1)
    with pytest.raises(ValueError):
        CachePolicyTTL(rag_ttl_seconds=MAX_TTL_SECONDS + 1)
    with pytest.raises(ValueError):
        RedisConfig(default_ttl_seconds=MAX_TTL_SECONDS + 1)

    # 2. Invalid / non-finite cached Pydantic payloads are rejected.
    fake.set("nan_emb", '{"model_name":"m","vector":[0.1,NaN]}', ex=60)
    assert mgr.get_json("nan_emb", model_cls=EmbeddingCacheModel) is None
    fake.set("empty_emb", '{"model_name":"m","vector":[]}', ex=60)
    assert mgr.get_json("empty_emb", model_cls=EmbeddingCacheModel) is None

    # 3. Incomplete RAG results (empty matches or mismatched context) are rejected & not cached.
    embedder = EmbeddingManager()
    store = ChromaVectorStore(
        collection_name="test_incomplete_rag",
        persist_directory=tmp_path / "chroma_incomplete",
    )
    retriever = CampaignKnowledgeRetriever(
        loader=DocumentLoader(dataset_dir="dataset", repo_root="."),
        chunker=DocumentChunker(max_chars=650, overlap_chars=80),
        embedder=embedder,
        vector_store=store,
    )
    retriever.build_index(include_measurement_definitions=True)

    no_match_res = svc.get_or_retrieve_rag(
        retriever,
        "Starbucks attribution",
        campaign_id="campaign_99",  # non-existent campaign -> matches == []
        as_of="2026-06-05",
        top_k=3,
        include_global_guidelines=False,
    )
    assert no_match_res.matches == []
    rag_key = svc.keys.rag_retrieval_key(
        query="Starbucks attribution",
        campaign_id="campaign_99",
        as_of="2026-06-05",
        top_k=3,
        include_global_guidelines=False,
        source_type=None,
        embedding_model=embedder.model_name,
    )
    assert fake.get(rag_key) is None  # Incomplete/empty result was NOT cached!

    # Injecting a corrupted mismatched-campaign RetrievalResult under a valid key is rejected.
    real_key = svc.keys.rag_retrieval_key(
        query="Starbucks attribution",
        campaign_id="campaign_03",
        as_of="2026-06-05",
        top_k=3,
        include_global_guidelines=False,
        source_type=None,
        embedding_model=embedder.model_name,
    )
    fake.set(
        real_key,
        '{"query":"Starbucks attribution","campaign_id":"campaign_99","as_of":"2026-06-05","total_indexed_chunks":10,"matches":[]}',
        ex=60,
    )
    real_res = svc.get_or_retrieve_rag(
        retriever,
        "Starbucks attribution",
        campaign_id="campaign_03",
        as_of="2026-06-05",
        top_k=3,
        include_global_guidelines=False,
    )
    assert len(real_res.matches) >= 1
    assert all(m.campaign_id == "campaign_03" for m in real_res.matches)

    # 4. Verify no allocation decision cache methods exist on GrowthOrbitCacheService.
    cache_methods = [m for m in dir(svc) if not m.startswith("_")]
    assert not any("alloc" in m.lower() or "optim" in m.lower() for m in cache_methods)
