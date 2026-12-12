"""High-level optional cache service wrapping RAG, embeddings, briefs, creatives, and parsing."""

from __future__ import annotations

import math
from typing import Callable

from pydantic import BaseModel, Field, field_validator

from cache.cache_keys import CacheKeyBuilder
from cache.redis_manager import MAX_TTL_SECONDS, RedisManager
from rag.embedding_manager import EmbeddingManager
from rag.retriever import CampaignKnowledgeRetriever, RetrievalResult
from tools.brief_retriever import BriefRetriever, CampaignBriefRecord
from tools.request_parser import ParsedDirectives, RequestParser


class CachePolicyTTL(BaseModel):
    """Configurable non-permanent, bounded TTL policy (seconds) per cache category."""

    rag_ttl_seconds: int = Field(default=1800, gt=0, le=MAX_TTL_SECONDS)
    embedding_ttl_seconds: int = Field(default=86400, gt=0, le=MAX_TTL_SECONDS)
    brief_ttl_seconds: int = Field(default=21600, gt=0, le=MAX_TTL_SECONDS)
    creative_ttl_seconds: int = Field(default=86400, gt=0, le=MAX_TTL_SECONDS)
    request_parse_ttl_seconds: int = Field(default=3600, gt=0, le=MAX_TTL_SECONDS)


class EmbeddingCacheModel(BaseModel):
    """Validated embedding vector stored in cache."""

    model_name: str = Field(min_length=1)
    vector: list[float] = Field(min_length=1)

    @field_validator("vector")
    @classmethod
    def _validate_finite_vector(cls, value: list[float]) -> list[float]:
        if not all(math.isfinite(v) for v in value):
            raise ValueError("Embedding vector must contain only finite floats.")
        return value


class CreativeDescriptorCacheModel(BaseModel):
    """Validated multimodal creative analysis descriptor."""

    ad_id: str = Field(min_length=1)
    media_path: str = ""
    model_name: str = Field(min_length=1)
    prompt_version: str = Field(min_length=1)
    visual_summary: str = Field(min_length=1)
    creative_elements: list[str] = Field(default_factory=list)
    messaging: str = ""
    on_screen_text: list[str] = Field(default_factory=list)
    key_timestamps: list[str] = Field(default_factory=list)
    cta_notes: str = ""
    audience_signals: list[str] = Field(default_factory=list)
    potential_improvements: list[str] = Field(default_factory=list)


class CacheTelemetry(BaseModel):
    """Tracks cache hits, misses, and fallback reads."""

    hits: int = 0
    misses: int = 0
    fallbacks: int = 0


class GrowthOrbitCacheService:
    """Optional Redis cache coordinator that never acts as source of truth."""

    def __init__(
        self,
        *,
        redis_manager: RedisManager | None = None,
        key_builder: CacheKeyBuilder | None = None,
        ttl_policy: CachePolicyTTL | None = None,
    ) -> None:
        self.redis = redis_manager or RedisManager()
        self.keys = key_builder or CacheKeyBuilder()
        self.ttl_policy = ttl_policy or CachePolicyTTL()
        self.telemetry = CacheTelemetry()

    def get_or_retrieve_rag(
        self,
        retriever: CampaignKnowledgeRetriever,
        query: str,
        *,
        campaign_id: str | None = None,
        as_of: str | None = None,
        top_k: int = 5,
        include_global_guidelines: bool = True,
        source_type: str | None = None,
        index_version: str = "rag_v1",
    ) -> RetrievalResult:
        """Return validated cached RAG retrieval or compute from ChromaDB on miss/failure."""
        if not query.strip() or top_k <= 0:
            return retriever.retrieve(
                query,
                campaign_id=campaign_id,
                as_of=as_of,
                top_k=top_k,
                include_global_guidelines=include_global_guidelines,
                source_type=source_type,
            )

        key = self.keys.rag_retrieval_key(
            query=query,
            campaign_id=campaign_id,
            as_of=as_of,
            top_k=top_k,
            include_global_guidelines=include_global_guidelines,
            source_type=source_type,
            embedding_model=retriever.embedder.model_name,
            index_version=index_version,
        )
        cached = self.redis.get_json(key, model_cls=RetrievalResult)
        if (
            isinstance(cached, RetrievalResult)
            and cached.campaign_id == campaign_id
            and cached.as_of == as_of
            and cached.total_indexed_chunks > 0
            and bool(cached.matches)
        ):
            self.telemetry.hits += 1
            return cached

        self.telemetry.misses += 1
        if retriever.vector_store.count() == 0:
            return retriever.retrieve(
                query,
                campaign_id=campaign_id,
                as_of=as_of,
                top_k=top_k,
                include_global_guidelines=include_global_guidelines,
                source_type=source_type,
            )

        query_embedding = self.get_or_embed_query(retriever.embedder, query)
        result = retriever.retrieve(
            query,
            campaign_id=campaign_id,
            as_of=as_of,
            top_k=top_k,
            include_global_guidelines=include_global_guidelines,
            source_type=source_type,
            query_embedding=query_embedding or None,
        )
        # Never cache incomplete/empty-index results.
        if result.total_indexed_chunks > 0 and result.matches:
            if not self.redis.set_json(key, result, ttl_seconds=self.ttl_policy.rag_ttl_seconds):
                self.telemetry.fallbacks += 1
        return result

    def get_or_embed_query(
        self,
        embedder: EmbeddingManager,
        query: str,
    ) -> list[float]:
        """Return validated cached query embedding or compute via SentenceTransformer."""
        q_clean = query.strip()
        if not q_clean:
            return []

        key = self.keys.embedding_key(text=q_clean, model_name=embedder.model_name)
        cached = self.redis.get_json(key, model_cls=EmbeddingCacheModel)
        if isinstance(cached, EmbeddingCacheModel) and cached.model_name == embedder.model_name:
            self.telemetry.hits += 1
            return cached.vector

        self.telemetry.misses += 1
        vec = embedder.embed_query(q_clean)
        if vec:
            payload = EmbeddingCacheModel(model_name=embedder.model_name, vector=vec)
            if not self.redis.set_json(key, payload, ttl_seconds=self.ttl_policy.embedding_ttl_seconds):
                self.telemetry.fallbacks += 1
        return vec

    def get_or_load_brief(
        self,
        brief_retriever: BriefRetriever,
        campaign_id: str,
        *,
        parser_version: str = "brief_v1",
    ) -> CampaignBriefRecord:
        """Return validated cached CampaignBriefRecord or load from Markdown file."""
        key = self.keys.campaign_brief_key(campaign_id=campaign_id, parser_version=parser_version)
        cached = self.redis.get_json(key, model_cls=CampaignBriefRecord)
        if isinstance(cached, CampaignBriefRecord) and cached.campaign_id == campaign_id:
            self.telemetry.hits += 1
            return cached

        self.telemetry.misses += 1
        record = brief_retriever.get_brief(campaign_id)
        if not self.redis.set_json(key, record, ttl_seconds=self.ttl_policy.brief_ttl_seconds):
            self.telemetry.fallbacks += 1
        return record

    def get_creative_descriptor(
        self,
        *,
        ad_id: str,
        media_path: str,
        model_name: str,
        prompt_version: str = "vision_v1",
    ) -> CreativeDescriptorCacheModel | None:
        """Retrieve a validated creative descriptor if cached."""
        key = self.keys.creative_descriptor_key(
            ad_id=ad_id,
            media_path=media_path,
            model_name=model_name,
            prompt_version=prompt_version,
        )
        cached = self.redis.get_json(key, model_cls=CreativeDescriptorCacheModel)
        if isinstance(cached, CreativeDescriptorCacheModel) and cached.ad_id == ad_id:
            self.telemetry.hits += 1
            return cached
        self.telemetry.misses += 1
        return None

    def set_creative_descriptor(self, descriptor: CreativeDescriptorCacheModel) -> bool:
        """Cache a validated creative analysis descriptor with bounded TTL."""
        key = self.keys.creative_descriptor_key(
            ad_id=descriptor.ad_id,
            media_path=descriptor.media_path,
            model_name=descriptor.model_name,
            prompt_version=descriptor.prompt_version,
        )
        ok = self.redis.set_json(
            key, descriptor, ttl_seconds=self.ttl_policy.creative_ttl_seconds
        )
        if not ok:
            self.telemetry.fallbacks += 1
        return ok

    def get_or_parse_directives(
        self,
        *,
        case_id: str,
        campaign_id: str,
        as_of: str,
        question: str,
        parser_version: str = "req_v1",
        parser_fn: Callable[[str, str], ParsedDirectives] | None = None,
    ) -> ParsedDirectives:
        """Return validated cached ParsedDirectives or compute deterministically."""
        key = self.keys.request_parse_key(
            case_id=case_id,
            campaign_id=campaign_id,
            as_of=as_of,
            question=question,
            parser_version=parser_version,
        )
        cached = self.redis.get_json(key, model_cls=ParsedDirectives)
        if isinstance(cached, ParsedDirectives):
            self.telemetry.hits += 1
            return cached

        self.telemetry.misses += 1
        fn = parser_fn or RequestParser.extract_directives
        parsed = fn(question, as_of)
        if not self.redis.set_json(
            key, parsed, ttl_seconds=self.ttl_policy.request_parse_ttl_seconds
        ):
            self.telemetry.fallbacks += 1
        return parsed
