"""Multimodal Creative Intelligence Engine backed by Gemini Vision and Redis caching."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, Field

from cache.cache_service import CreativeDescriptorCacheModel, GrowthOrbitCacheService
from llm.gemini_client import GeminiClient, GeminiClientError
from tools.brief_retriever import CampaignBriefRecord
from tools.confidence_engine import ConfidenceAssessmentReport
from tools.evidence_retriever import AdCatalogRecord, RetrievedCaseEvidence, VideoSegmentRecord
from tools.request_parser import MarketingRequestRecord
from tools.validator import CreativeRecommendationItem, EvidenceRefItem

_CREATIVE_VISION_SYSTEM_PROMPT = """You are GrowthOrbit AI's Creative Intelligence Analyst.
Analyze ONLY what is visibly/audibly present in the provided image/carousel/video asset and supplied ad copy/CTA.
STRICT RULES:
1. Never invent performance metrics, conversion counts, spend numbers, or A/B test results.
2. Separate observed visual/creative elements from potential creative improvements.
3. Keep key_timestamps in MM:SS-MM:SS format only when actually observed in video media.
4. Output valid JSON matching the requested schema."""

_CREATIVE_RECS_SYSTEM_PROMPT = """You are GrowthOrbit AI's Creative Recommendation Synthesizer.
Generate actionable creative recommendations strictly grounded in the provided pre-cutoff evidence, video segment metrics, and creative descriptors.
STRICT RULES:
1. Every ad_variant_id must be one of the supplied ad IDs (or null if general).
2. Every source_id must be copied verbatim from the supplied allowed_source_ids list (never invent IDs or cite post-cutoff records).
3. Reference exact timestamps from video_segment_metrics (e.g. '00:03-00:04') when recommending video edits.
4. Never fabricate numeric performance metrics or override budget allocations."""


class _GeminiAssetVisionPayload(BaseModel):
    visual_summary: str = Field(min_length=1)
    creative_elements: list[str] = Field(default_factory=list)
    messaging: str = ""
    on_screen_text: list[str] = Field(default_factory=list)
    key_timestamps: list[str] = Field(default_factory=list)
    cta_notes: str = ""
    audience_signals: list[str] = Field(default_factory=list)
    potential_improvements: list[str] = Field(default_factory=list)


class _GeminiCreativeRecsPayload(BaseModel):
    recommendations: list[CreativeRecommendationItem] = Field(default_factory=list)


class VideoSegmentInsight(BaseModel):
    """Deterministic pre-cutoff engagement metrics for a single video segment row."""

    segment_report_id: str
    delivery_id: str
    ad_id: str
    timestamp_range: str
    playbacks_at_start: int
    playbacks_at_end: int
    retention_pct: float | None = None
    cta_clicks: int | None = None
    cta_clicks_per_100_starts: float | None = None
    reported_on: str


class CreativeIntelligenceOutput(BaseModel):
    """Structured creative intelligence report with grounded recommendations and provenance."""

    case_id: str
    descriptors_by_ad: dict[str, CreativeDescriptorCacheModel] = Field(default_factory=dict)
    segment_insights: list[VideoSegmentInsight] = Field(default_factory=list)
    recommendations: list[CreativeRecommendationItem] = Field(default_factory=list)
    evidence_refs: list[EvidenceRefItem] = Field(default_factory=list)
    cache_hits: int = 0
    cache_misses: int = 0
    used_fallback: bool = False
    warnings: list[str] = Field(default_factory=list)


class CreativeIntelligenceAnalyzer:
    """Inspects campaign creative assets via Gemini Vision + Redis descriptor caching."""

    PROMPT_VERSION = "vision_v2"

    def __init__(
        self,
        *,
        gemini_client: GeminiClient | None = None,
        cache_service: GrowthOrbitCacheService | None = None,
        dataset_dir: str | Path = "dataset",
    ) -> None:
        self.gemini = gemini_client or GeminiClient()
        self.cache = cache_service or GrowthOrbitCacheService()
        self.dataset_dir = Path(dataset_dir)

    @staticmethod
    def _format_ms(ms: int) -> str:
        total_seconds = ms / 1000.0
        minutes = int(total_seconds // 60)
        rem = total_seconds - minutes * 60
        if abs(rem - round(rem)) < 1e-6:
            return f"{minutes:02d}:{int(round(rem)):02d}"
        return f"{minutes:02d}:{rem:04.1f}"

    @classmethod
    def summarize_video_segments(
        cls, evidence: RetrievedCaseEvidence
    ) -> list[VideoSegmentInsight]:
        """Deterministically summarize pre-cutoff video_segment_metrics rows."""
        delivery_to_ad = {d.delivery_id: d.ad_id for d in evidence.deliveries}
        insights: list[VideoSegmentInsight] = []
        for delivery_id, segments in sorted(evidence.video_segments_by_delivery.items()):
            ad_id = delivery_to_ad.get(delivery_id, "")
            for seg in segments:
                if not evidence.registry.is_valid_citation(seg.segment_report_id):
                    continue
                retention = (
                    round(100.0 * seg.playbacks_at_end / seg.playbacks_at_start, 2)
                    if seg.playbacks_at_start > 0
                    else None
                )
                cta_rate = (
                    round(100.0 * seg.cta_clicks / seg.playbacks_at_start, 2)
                    if seg.cta_clicks is not None and seg.playbacks_at_start > 0
                    else None
                )
                insights.append(
                    VideoSegmentInsight(
                        segment_report_id=seg.segment_report_id,
                        delivery_id=delivery_id,
                        ad_id=ad_id,
                        timestamp_range=f"{cls._format_ms(seg.segment_start_ms)}-{cls._format_ms(seg.segment_end_ms)}",
                        playbacks_at_start=seg.playbacks_at_start,
                        playbacks_at_end=seg.playbacks_at_end,
                        retention_pct=retention,
                        cta_clicks=seg.cta_clicks,
                        cta_clicks_per_100_starts=cta_rate,
                        reported_on=seg.reported_on,
                    )
                )
        return insights

    def _resolve_media_files(self, ad: AdCatalogRecord) -> list[Path]:
        raw_list = ad.media_files or [p.strip() for p in ad.media_path.split("\n") if p.strip()]
        resolved: list[Path] = []
        for rel in raw_list:
            candidate = Path(rel)
            if not candidate.is_absolute():
                candidate = self.dataset_dir / rel
            if candidate.is_file():
                resolved.append(candidate)
        return resolved

    def inspect_ad_asset(
        self,
        ad: AdCatalogRecord,
        *,
        brand_context: str = "",
    ) -> tuple[CreativeDescriptorCacheModel, bool, bool]:
        """Return (descriptor, cache_hit, used_fallback) for a single ad creative."""
        model_name = self.gemini.config.vision_model
        cache_media_key = ad.media_path or "text-only"
        cached = self.cache.get_creative_descriptor(
            ad_id=ad.ad_id,
            media_path=cache_media_key,
            model_name=model_name,
            prompt_version=self.PROMPT_VERSION,
        )
        if cached is not None:
            return cached, True, False

        resolved_files = self._resolve_media_files(ad)
        if self.gemini.is_configured and (resolved_files or (ad.ad_copy or "").strip()):
            prompt = (
                f"Inspect creative asset for ad_id='{ad.ad_id}', brand='{ad.brand}'.\n"
                f"Campaign context: {brand_context or 'N/A'}\n"
                f"Ad copy: {ad.ad_copy or 'N/A'}\n"
                f"CTA: {ad.cta or 'N/A'}\n"
                f"Media files ({len(resolved_files)}): {', '.join(f.name for f in resolved_files) or 'text-only'}\n"
                "Extract visual_summary, creative_elements, messaging, on_screen_text, "
                "key_timestamps, cta_notes, audience_signals, and potential_improvements."
            )
            try:
                if resolved_files:
                    payload = self.gemini.generate_multimodal_structured(
                        prompt=prompt,
                        media_paths=resolved_files,
                        response_model=_GeminiAssetVisionPayload,
                        system_instruction=_CREATIVE_VISION_SYSTEM_PROMPT,
                        model_name=model_name,
                        operation="creative_vision_analysis",
                    )
                else:
                    payload = self.gemini.generate_structured(
                        prompt=prompt,
                        response_model=_GeminiAssetVisionPayload,
                        system_instruction=_CREATIVE_VISION_SYSTEM_PROMPT,
                        model_name=self.gemini.config.reasoning_model,
                        operation="creative_copy_analysis",
                    )
                descriptor = CreativeDescriptorCacheModel(
                    ad_id=ad.ad_id,
                    media_path=cache_media_key,
                    model_name=model_name,
                    prompt_version=self.PROMPT_VERSION,
                    visual_summary=payload.visual_summary,
                    creative_elements=payload.creative_elements,
                    messaging=payload.messaging,
                    on_screen_text=payload.on_screen_text,
                    key_timestamps=payload.key_timestamps,
                    cta_notes=payload.cta_notes,
                    audience_signals=payload.audience_signals,
                    potential_improvements=payload.potential_improvements,
                )
                self.cache.set_creative_descriptor(descriptor)
                return descriptor, False, False
            except GeminiClientError:
                pass

        # Deterministic copy/CTA fallback when Gemini or media files are unavailable.
        fallback_desc = CreativeDescriptorCacheModel(
            ad_id=ad.ad_id,
            media_path=cache_media_key,
            model_name="deterministic-copy-fallback",
            prompt_version=self.PROMPT_VERSION,
            visual_summary=(
                f"Creative asset ({cache_media_key}) for {ad.brand}; "
                f"ad copy: {(ad.ad_copy or 'N/A').strip()}"
            ),
            creative_elements=["ad_copy", "cta"] + (["media_asset"] if resolved_files else []),
            messaging=(ad.ad_copy or "").strip(),
            cta_notes=(ad.cta or "").strip(),
            audience_signals=[f"Brand context: {ad.brand}", f"Source: {ad.ad_source}"],
            potential_improvements=(
                ["Verify primary CTA clarity and opening visual hook against pre-cutoff segment engagement."]
            ),
        )
        return fallback_desc, False, True

    def _build_deterministic_recommendations(
        self,
        *,
        evidence: RetrievedCaseEvidence,
        descriptors: dict[str, CreativeDescriptorCacheModel],
        segment_insights: list[VideoSegmentInsight],
    ) -> tuple[list[CreativeRecommendationItem], list[EvidenceRefItem]]:
        recs: list[CreativeRecommendationItem] = []
        refs: list[EvidenceRefItem] = []
        seen_refs: set[str] = set()

        # Highlight highest-CTA pre-cutoff video segment if available.
        if segment_insights:
            best_seg = max(
                segment_insights,
                key=lambda s: (
                    s.cta_clicks_per_100_starts if s.cta_clicks_per_100_starts is not None else -1.0,
                    s.cta_clicks if s.cta_clicks is not None else -1,
                ),
            )
            if evidence.registry.is_valid_citation(best_seg.segment_report_id):
                recs.append(
                    CreativeRecommendationItem(
                        ad_variant_id=best_seg.ad_id or None,
                        element="video opening / high-CTA segment",
                        proposed_change=(
                            f"Feature the {best_seg.timestamp_range} segment earlier in the creative "
                            "to test lift in qualifying conversions while keeping secondary limits within bounds."
                        ),
                        reference=best_seg.timestamp_range,
                        reason=(
                            f"Segment {best_seg.timestamp_range} recorded "
                            f"{best_seg.cta_clicks} CTA clicks across {best_seg.playbacks_at_start} playbacks."
                        ),
                        source_id=best_seg.segment_report_id,
                    )
                )
                if best_seg.segment_report_id not in seen_refs:
                    seen_refs.add(best_seg.segment_report_id)
                    refs.append(
                        EvidenceRefItem(
                            source_id=best_seg.segment_report_id,
                            detail=(
                                f"Video segment {best_seg.timestamp_range} for {best_seg.ad_id or best_seg.delivery_id}: "
                                f"{best_seg.cta_clicks} CTA clicks / {best_seg.playbacks_at_start} starts."
                            ),
                        )
                    )

        for ad_id, desc in sorted(descriptors.items()):
            if desc.potential_improvements and evidence.registry.is_valid_citation(ad_id) and not recs:
                recs.append(
                    CreativeRecommendationItem(
                        ad_variant_id=ad_id,
                        element="messaging / CTA",
                        proposed_change=desc.potential_improvements[0],
                        reference=desc.key_timestamps[0] if desc.key_timestamps else None,
                        reason=f"Grounded in {ad_id} creative copy and descriptor analysis.",
                        source_id=ad_id,
                    )
                )
            if evidence.registry.is_valid_citation(ad_id) and ad_id not in seen_refs:
                seen_refs.add(ad_id)
                refs.append(
                    EvidenceRefItem(
                        source_id=ad_id,
                        detail=f"Creative descriptor for {ad_id} ({desc.visual_summary[:120]}).",
                    )
                )

        return recs, refs

    def analyze_case_creatives(
        self,
        *,
        request: MarketingRequestRecord,
        brief: CampaignBriefRecord,
        evidence: RetrievedCaseEvidence,
        confidence_report: ConfidenceAssessmentReport,
    ) -> CreativeIntelligenceOutput:
        """Inspect relevant case creatives and generate grounded recommendations."""
        segment_insights = self.summarize_video_segments(evidence)
        descriptors: dict[str, CreativeDescriptorCacheModel] = {}
        cache_hits = 0
        cache_misses = 0
        any_fallback = False
        warnings: list[str] = []

        # Prioritize ads directly used in case deliveries/candidates, then peer ads in catalog.
        case_ad_ids = {d.ad_id for d in evidence.deliveries}
        ordered_ads: list[AdCatalogRecord] = [
            evidence.ads_by_id[aid] for aid in sorted(case_ad_ids) if aid in evidence.ads_by_id
        ]
        for aid in sorted(evidence.ads_by_id):
            if aid not in case_ad_ids:
                ordered_ads.append(evidence.ads_by_id[aid])

        for ad in ordered_ads:
            desc, hit, fb = self.inspect_ad_asset(ad, brand_context=brief.about)
            descriptors[ad.ad_id] = desc
            if hit:
                cache_hits += 1
            else:
                cache_misses += 1
            if fb:
                any_fallback = True

        allowed_ids = sorted(evidence.registry.eligible_ids())
        excluded_ids = evidence.registry.excluded_ids()
        det_recs, det_refs = self._build_deterministic_recommendations(
            evidence=evidence,
            descriptors=descriptors,
            segment_insights=segment_insights,
        )

        final_recs: list[CreativeRecommendationItem] = []
        if self.gemini.is_configured and (descriptors or segment_insights):
            candidate_context = [
                {
                    "ad_id": c.ad_variant_id,
                    "scope_id": c.scope_id,
                    "evidence_status": c.evidence_status,
                    "is_fundable": c.is_fundable,
                    "primary": c.primary.model_dump(mode="json"),
                    "secondary": c.secondary.model_dump(mode="json"),
                }
                for c in confidence_report.candidates
            ]
            prompt = (
                f"Case ID: {request.case_id}\n"
                f"Question: {request.question}\n"
                f"as_of cutoff: {request.as_of}\n"
                f"Creative descriptors JSON:\n{json.dumps({k: v.model_dump(mode='json') for k, v in descriptors.items()})}\n"
                f"Pre-cutoff video segment insights JSON:\n{json.dumps([s.model_dump(mode='json') for s in segment_insights])}\n"
                f"Deterministic candidate metrics JSON:\n{json.dumps(candidate_context)}\n"
                f"Allowed pre-cutoff source_ids: {json.dumps(allowed_ids)}\n"
                "Propose concise, actionable CreativeRecommendationItem entries grounded ONLY in the evidence above."
            )
            try:
                rec_payload = self.gemini.generate_structured(
                    prompt=prompt,
                    response_model=_GeminiCreativeRecsPayload,
                    system_instruction=_CREATIVE_RECS_SYSTEM_PROMPT,
                    model_name=self.gemini.config.reasoning_model,
                    operation="creative_recommendations",
                )
                for rec in rec_payload.recommendations:
                    if rec.ad_variant_id is not None and rec.ad_variant_id not in evidence.ads_by_id:
                        warnings.append(f"Dropped ungrounded recommendation for unknown ad '{rec.ad_variant_id}'.")
                        continue
                    if rec.source_id is not None:
                        if rec.source_id in excluded_ids or not evidence.registry.is_valid_citation(rec.source_id):
                            warnings.append(
                                f"Dropped recommendation citing invalid/post-cutoff source '{rec.source_id}'."
                            )
                            continue
                    final_recs.append(rec)
            except GeminiClientError as exc:
                any_fallback = True
                warnings.append(f"Creative recommendation Gemini fallback activated: {exc}")

        if not final_recs:
            final_recs = det_recs

        # Ensure every recommendation source_id is captured in grounded evidence_refs.
        ref_ids = {r.source_id for r in det_refs}
        for rec in final_recs:
            if (
                rec.source_id
                and rec.source_id not in ref_ids
                and evidence.registry.is_valid_citation(rec.source_id)
            ):
                ref_ids.add(rec.source_id)
                det_refs.append(
                    EvidenceRefItem(
                        source_id=rec.source_id,
                        detail=f"Creative recommendation support for {rec.ad_variant_id or 'campaign'}: {rec.element}.",
                    )
                )

        return CreativeIntelligenceOutput(
            case_id=request.case_id,
            descriptors_by_ad=descriptors,
            segment_insights=segment_insights,
            recommendations=final_recs,
            evidence_refs=det_refs,
            cache_hits=cache_hits,
            cache_misses=cache_misses,
            used_fallback=any_fallback,
            warnings=warnings,
        )
