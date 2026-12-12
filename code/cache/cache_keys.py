"""Deterministic, collision-resistant cache key builders for GrowthOrbit AI."""

from __future__ import annotations

import hashlib
import json
from typing import Any


class CacheKeyBuilder:
    """Constructs versioned, context-scoped Redis keys preventing cross-campaign/cutoff collisions."""

    def __init__(self, namespace: str = "growthorbit", schema_version: str = "v1") -> None:
        self.prefix = f"{namespace}:{schema_version}"

    @staticmethod
    def _hash_payload(payload: dict[str, Any]) -> str:
        canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]

    def rag_retrieval_key(
        self,
        *,
        query: str,
        campaign_id: str | None,
        as_of: str | None,
        top_k: int,
        include_global_guidelines: bool,
        source_type: str | None,
        embedding_model: str,
        index_version: str = "rag_v1",
    ) -> str:
        """Build key for RAG retrieval scoped by campaign_id, as_of, query, and model/index version."""
        camp_tag = campaign_id or "global"
        cutoff_tag = as_of or "no_cutoff"
        digest = self._hash_payload(
            {
                "query": " ".join(query.split()),
                "campaign_id": camp_tag,
                "as_of": cutoff_tag,
                "top_k": top_k,
                "include_global_guidelines": include_global_guidelines,
                "source_type": source_type or "all",
                "embedding_model": embedding_model,
                "index_version": index_version,
            }
        )
        return f"{self.prefix}:rag:{camp_tag}:{cutoff_tag}:{digest}"

    def embedding_key(
        self,
        *,
        text: str,
        model_name: str,
        normalization_version: str = "l2_v1",
    ) -> str:
        """Build key for normalized embedding vectors scoped by model and normalization version."""
        digest = self._hash_payload(
            {
                "text": text.strip(),
                "model_name": model_name,
                "normalization_version": normalization_version,
            }
        )
        return f"{self.prefix}:emb:{digest}"

    def campaign_brief_key(
        self,
        *,
        campaign_id: str,
        parser_version: str = "brief_v1",
    ) -> str:
        """Build key for parsed CampaignBriefRecord."""
        return f"{self.prefix}:brief:{campaign_id}:{parser_version}"

    def creative_descriptor_key(
        self,
        *,
        ad_id: str,
        media_path: str,
        model_name: str,
        prompt_version: str = "vision_v1",
    ) -> str:
        """Build key for cached multimodal creative descriptors."""
        digest = self._hash_payload(
            {
                "ad_id": ad_id,
                "media_path": media_path,
                "model_name": model_name,
                "prompt_version": prompt_version,
            }
        )
        return f"{self.prefix}:creative:{ad_id}:{digest}"

    def request_parse_key(
        self,
        *,
        case_id: str,
        campaign_id: str,
        as_of: str,
        question: str,
        parser_version: str = "req_v1",
    ) -> str:
        """Build key for repeated request directive parsing scoped by case, campaign, and as_of."""
        digest = self._hash_payload(
            {
                "case_id": case_id,
                "campaign_id": campaign_id,
                "as_of": as_of,
                "question": question,
                "parser_version": parser_version,
            }
        )
        return f"{self.prefix}:reqparse:{campaign_id}:{as_of}:{case_id}:{digest}"
