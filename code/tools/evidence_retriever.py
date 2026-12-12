"""Temporal-safe evidence retriever across all 8 SQLite databases."""

from __future__ import annotations

from pathlib import Path
from pydantic import BaseModel, Field

from tools.database_manager import DatabaseManager
from tools.evidence_registry import EvidenceRegistry


class CaseScopeRecord(BaseModel):
    scope_id: str
    case_id: str | None = None
    country: str
    region: str | None = None
    audience: str
    platform: str
    channel: str
    device: str | None = None
    os: str | None = None
    language: str | None = None
    age_band: str | None = None
    eligible: int | None = None
    max_spend_usd: float | None = None


class AdCatalogRecord(BaseModel):
    ad_id: str
    campaign_id: str
    ad_copy: str | None = None
    cta: str | None = None
    media_path: str
    media_files: list[str] = Field(default_factory=list)
    ad_source: str
    brand: str


class DeliveryRecord(BaseModel):
    delivery_id: str
    scope_id: str
    delivery_date: str
    impressions: int
    clicks: int
    interactions: int | None = None
    video_starts: int | None = None
    spend_usd: float
    ad_id: str


class OutcomeSnapshotRecord(BaseModel):
    report_id: str
    delivery_id: str
    event: str
    stage: str
    count: int | None = None
    reported_on: str
    settles_on: str | None = None
    measurement_definition: str | None = None


class SecondarySnapshotRecord(BaseModel):
    report_id: str
    delivery_id: str
    metric: str
    numerator: int | None = None
    denominator: int | None = None
    window_days: int
    reported_on: str
    settles_on: str | None = None


class AdLimitRecord(BaseModel):
    limit_id: str
    scope_id: str
    ad_id: str
    max_spend_usd: float | None = None
    remaining_capacity: int | None = None
    effective_on: str
    reported_on: str
    reason: str


class ABTestRowRecord(BaseModel):
    comparison_id: str
    arm_id: str
    delivery_id: str
    assignment_method: str
    changed_element: str
    held_fixed: str
    reported_on: str


class VideoSegmentRecord(BaseModel):
    segment_report_id: str
    delivery_id: str
    segment_start_ms: int
    segment_end_ms: int
    playbacks_at_start: int
    playbacks_at_end: int
    cta_clicks: int | None = None
    reported_on: str


class RetrievedCaseEvidence(BaseModel):
    """Complete cutoff-filtered evidence bundle for a single marketing request."""

    case_id: str
    campaign_id: str
    as_of: str
    scopes: list[CaseScopeRecord] = Field(default_factory=list)
    ads_by_id: dict[str, AdCatalogRecord] = Field(default_factory=dict)
    deliveries: list[DeliveryRecord] = Field(default_factory=list)
    outcome_by_delivery: dict[str, OutcomeSnapshotRecord] = Field(default_factory=dict)
    all_outcomes_by_delivery: dict[str, list[OutcomeSnapshotRecord]] = Field(default_factory=dict)
    pre_cutoff_outcome_history: dict[str, list[OutcomeSnapshotRecord]] = Field(default_factory=dict)
    secondary_by_delivery: dict[str, SecondarySnapshotRecord] = Field(default_factory=dict)
    all_secondary_by_delivery: dict[str, list[SecondarySnapshotRecord]] = Field(default_factory=dict)
    active_limits: dict[tuple[str, str], AdLimitRecord] = Field(default_factory=dict)
    ab_test_rows: list[ABTestRowRecord] = Field(default_factory=list)
    video_segments_by_delivery: dict[str, list[VideoSegmentRecord]] = Field(default_factory=dict)
    peer_deliveries: list[DeliveryRecord] = Field(default_factory=list)
    peer_scopes_by_id: dict[str, CaseScopeRecord] = Field(default_factory=dict)
    peer_outcomes_by_delivery: dict[str, OutcomeSnapshotRecord] = Field(default_factory=dict)
    peer_secondary_by_delivery: dict[str, SecondarySnapshotRecord] = Field(default_factory=dict)
    registry: EvidenceRegistry

    @property
    def eligible_scopes(self) -> list[CaseScopeRecord]:
        return [s for s in self.scopes if s.eligible == 1]

    @property
    def ineligible_scopes(self) -> list[CaseScopeRecord]:
        return [s for s in self.scopes if s.eligible == 0]


class EvidenceRetriever:
    """Retrieves and deduplicates case evidence under strict as_of temporal rules."""

    def __init__(self, db_manager: DatabaseManager, dataset_dir: str | Path = "dataset") -> None:
        self.db = db_manager
        self.dataset_dir = Path(dataset_dir)

    @staticmethod
    def _split_media_paths(media_path: str) -> list[str]:
        if not media_path:
            return []
        return [part.strip() for part in media_path.split("\n") if part.strip()]

    def retrieve_case_evidence(
        self,
        *,
        case_id: str,
        campaign_id: str,
        as_of: str,
        success_event: str,
        secondary_metric: str,
        reference_delivery_ids: list[str] | None = None,
    ) -> RetrievedCaseEvidence:
        """Retrieve all relevant case records strictly obeying as_of cutoffs."""
        registry = EvidenceRegistry(cutoff_date=as_of)
        registry.register(
            source_db="csv",
            source_table="marketing_requests",
            source_id=case_id,
            reporting_date=as_of,
            cutoff_eligible=True,
        )
        registry.register(
            source_db="markdown",
            source_table="campaign_briefs",
            source_id=campaign_id,
            reporting_date=as_of,
            cutoff_eligible=True,
        )

        # 1. Case scopes (both eligible and ineligible so exclusion reasoning works).
        scope_rows = self.db.fetch_all(
            "case_scopes",
            "SELECT * FROM case_scopes WHERE case_id = ? ORDER BY scope_id",
            (case_id,),
        )
        scopes = [CaseScopeRecord(**r) for r in scope_rows]
        for s in scopes:
            registry.register(
                source_db="case_scopes.sqlite",
                source_table="case_scopes",
                source_id=s.scope_id,
                reporting_date=None,
                cutoff_eligible=True,
            )

        scope_ids = [s.scope_id for s in scopes]
        deliveries: list[DeliveryRecord] = []
        if scope_ids:
            placeholders = ",".join("?" for _ in scope_ids)
            raw_deliv = self.db.fetch_all(
                "delivery_report",
                f"SELECT * FROM delivery_report WHERE scope_id IN ({placeholders}) ORDER BY delivery_id",
                scope_ids,
            )
            for r in raw_deliv:
                rec = DeliveryRecord(**r)
                is_elig = rec.delivery_date <= as_of
                registry.register(
                    source_db="delivery_report.sqlite",
                    source_table="delivery_report",
                    source_id=rec.delivery_id,
                    reporting_date=rec.delivery_date,
                    cutoff_eligible=is_elig,
                    exclusion_reason=None if is_elig else f"delivery_date {rec.delivery_date} > as_of {as_of}",
                )
                if is_elig:
                    deliveries.append(rec)

        delivery_ids = [d.delivery_id for d in deliveries]

        # 2. Ads catalog (all campaign ads + referenced ads).
        ad_rows = self.db.fetch_all(
            "ads",
            "SELECT * FROM ads WHERE campaign_id = ? ORDER BY ad_id",
            (campaign_id,),
        )
        ads_by_id: dict[str, AdCatalogRecord] = {}
        for r in ad_rows:
            files = self._split_media_paths(r["media_path"])
            rec = AdCatalogRecord(**r, media_files=files)
            ads_by_id[rec.ad_id] = rec
            registry.register(
                source_db="ads.sqlite",
                source_table="ads",
                source_id=rec.ad_id,
                reporting_date=None,
                cutoff_eligible=True,
            )

        # 3. Outcome reports: latest snapshot per (delivery_id, event) with reported_on <= as_of.
        outcome_by_delivery: dict[str, OutcomeSnapshotRecord] = {}
        all_outcomes_by_delivery: dict[str, list[OutcomeSnapshotRecord]] = {}
        pre_cutoff_outcome_history: dict[str, list[OutcomeSnapshotRecord]] = {}
        if delivery_ids:
            placeholders = ",".join("?" for _ in delivery_ids)
            raw_outcomes = self.db.fetch_all(
                "outcome_reports",
                f"SELECT * FROM outcome_reports WHERE delivery_id IN ({placeholders}) "
                "ORDER BY delivery_id, event, reported_on DESC, report_id DESC",
                delivery_ids,
            )
            seen_events: set[tuple[str, str]] = set()
            for r in raw_outcomes:
                rec = OutcomeSnapshotRecord(**r)
                if rec.reported_on > as_of:
                    registry.register(
                        source_db="outcome_reports.sqlite",
                        source_table="outcome_reports",
                        source_id=rec.report_id,
                        reporting_date=rec.reported_on,
                        cutoff_eligible=False,
                        exclusion_reason=f"reported_on {rec.reported_on} > as_of {as_of}",
                    )
                    continue
                pre_cutoff_outcome_history.setdefault(rec.delivery_id, []).append(rec)
                key = (rec.delivery_id, rec.event)
                if key not in seen_events:
                    seen_events.add(key)
                    registry.register(
                        source_db="outcome_reports.sqlite",
                        source_table="outcome_reports",
                        source_id=rec.report_id,
                        reporting_date=rec.reported_on,
                        cutoff_eligible=True,
                    )
                    all_outcomes_by_delivery.setdefault(rec.delivery_id, []).append(rec)
                    if rec.event == success_event and rec.stage == "outcome":
                        outcome_by_delivery[rec.delivery_id] = rec
                else:
                    # Keep older pre-cutoff snapshot registered as cutoff_eligible=True if needed
                    # (e.g., when a newer operational export sits above an earlier signed reconciliation).
                    is_signed_prior = bool(
                        rec.measurement_definition
                        and "signed" in rec.measurement_definition.lower()
                    )
                    registry.register(
                        source_db="outcome_reports.sqlite",
                        source_table="outcome_reports",
                        source_id=rec.report_id,
                        reporting_date=rec.reported_on,
                        cutoff_eligible=is_signed_prior,
                        exclusion_reason=None if is_signed_prior else "Superseded by newer pre-cutoff snapshot",
                    )

        # 4. Secondary reports: latest snapshot per (delivery_id, metric) with reported_on <= as_of.
        secondary_by_delivery: dict[str, SecondarySnapshotRecord] = {}
        all_secondary_by_delivery: dict[str, list[SecondarySnapshotRecord]] = {}
        if delivery_ids:
            placeholders = ",".join("?" for _ in delivery_ids)
            raw_sec = self.db.fetch_all(
                "secondary_reports",
                f"SELECT * FROM secondary_reports WHERE delivery_id IN ({placeholders}) "
                "ORDER BY delivery_id, metric, reported_on DESC, report_id DESC",
                delivery_ids,
            )
            seen_metrics: set[tuple[str, str]] = set()
            for r in raw_sec:
                rec = SecondarySnapshotRecord(**r)
                if rec.reported_on > as_of:
                    registry.register(
                        source_db="secondary_reports.sqlite",
                        source_table="secondary_reports",
                        source_id=rec.report_id,
                        reporting_date=rec.reported_on,
                        cutoff_eligible=False,
                        exclusion_reason=f"reported_on {rec.reported_on} > as_of {as_of}",
                    )
                    continue
                key = (rec.delivery_id, rec.metric)
                if key not in seen_metrics:
                    seen_metrics.add(key)
                    registry.register(
                        source_db="secondary_reports.sqlite",
                        source_table="secondary_reports",
                        source_id=rec.report_id,
                        reporting_date=rec.reported_on,
                        cutoff_eligible=True,
                    )
                    all_secondary_by_delivery.setdefault(rec.delivery_id, []).append(rec)
                    if rec.metric == secondary_metric:
                        secondary_by_delivery[rec.delivery_id] = rec
                else:
                    registry.register(
                        source_db="secondary_reports.sqlite",
                        source_table="secondary_reports",
                        source_id=rec.report_id,
                        reporting_date=rec.reported_on,
                        cutoff_eligible=False,
                        exclusion_reason="Superseded by newer pre-cutoff snapshot",
                    )

        # 5. Ad limits: latest row per (scope_id, ad_id) with reported_on <= as_of AND effective_on <= as_of.
        active_limits: dict[tuple[str, str], AdLimitRecord] = {}
        if scope_ids:
            placeholders = ",".join("?" for _ in scope_ids)
            raw_limits = self.db.fetch_all(
                "ad_limits",
                f"SELECT * FROM ad_limits WHERE scope_id IN ({placeholders}) "
                "ORDER BY scope_id, ad_id, effective_on DESC, reported_on DESC, limit_id DESC",
                scope_ids,
            )
            for r in raw_limits:
                rec = AdLimitRecord(**r)
                if rec.reported_on > as_of or rec.effective_on > as_of:
                    reason = (
                        f"reported_on {rec.reported_on} > as_of {as_of}"
                        if rec.reported_on > as_of
                        else f"effective_on {rec.effective_on} > as_of {as_of}"
                    )
                    registry.register(
                        source_db="ad_limits.sqlite",
                        source_table="ad_limits",
                        source_id=rec.limit_id,
                        reporting_date=rec.reported_on,
                        effective_date=rec.effective_on,
                        cutoff_eligible=False,
                        exclusion_reason=reason,
                    )
                    continue
                key = (rec.scope_id, rec.ad_id)
                if key not in active_limits:
                    active_limits[key] = rec
                    registry.register(
                        source_db="ad_limits.sqlite",
                        source_table="ad_limits",
                        source_id=rec.limit_id,
                        reporting_date=rec.reported_on,
                        effective_date=rec.effective_on,
                        cutoff_eligible=True,
                    )
                else:
                    registry.register(
                        source_db="ad_limits.sqlite",
                        source_table="ad_limits",
                        source_id=rec.limit_id,
                        reporting_date=rec.reported_on,
                        effective_date=rec.effective_on,
                        cutoff_eligible=False,
                        exclusion_reason="Superseded by newer effective ad_limit",
                    )

        # 6. A/B tests linked to case deliveries with reported_on <= as_of.
        ab_test_rows: list[ABTestRowRecord] = []
        if delivery_ids:
            placeholders = ",".join("?" for _ in delivery_ids)
            raw_ab = self.db.fetch_all(
                "ab_tests",
                f"SELECT * FROM ab_tests WHERE delivery_id IN ({placeholders}) "
                "ORDER BY comparison_id, arm_id, delivery_id",
                delivery_ids,
            )
            for r in raw_ab:
                rec = ABTestRowRecord(**r)
                is_elig = rec.reported_on <= as_of
                registry.register(
                    source_db="ab_tests.sqlite",
                    source_table="ab_tests",
                    source_id=rec.comparison_id,
                    reporting_date=rec.reported_on,
                    cutoff_eligible=is_elig,
                    exclusion_reason=None if is_elig else f"reported_on {rec.reported_on} > as_of {as_of}",
                )
                if is_elig:
                    ab_test_rows.append(rec)

        # 7. Video segment metrics linked to case deliveries with reported_on <= as_of.
        video_segments_by_delivery: dict[str, list[VideoSegmentRecord]] = {}
        if delivery_ids:
            placeholders = ",".join("?" for _ in delivery_ids)
            raw_vsm = self.db.fetch_all(
                "video_segment_metrics",
                f"SELECT * FROM video_segment_metrics WHERE delivery_id IN ({placeholders}) "
                "ORDER BY delivery_id, segment_start_ms",
                delivery_ids,
            )
            for r in raw_vsm:
                rec = VideoSegmentRecord(**r)
                is_elig = rec.reported_on <= as_of
                registry.register(
                    source_db="video_segment_metrics.sqlite",
                    source_table="video_segment_metrics",
                    source_id=rec.segment_report_id,
                    reporting_date=rec.reported_on,
                    cutoff_eligible=is_elig,
                    exclusion_reason=None if is_elig else f"reported_on {rec.reported_on} > as_of {as_of}",
                )
                if is_elig:
                    video_segments_by_delivery.setdefault(rec.delivery_id, []).append(rec)

        # 8. Peer benchmarks (and any explicitly referenced delivery IDs like delivery_1963).
        peer_deliveries, peer_scopes_by_id, peer_outcomes, peer_secondary = self._retrieve_peer_and_refs(
            campaign_id=campaign_id,
            as_of=as_of,
            reference_delivery_ids=reference_delivery_ids or [],
            registry=registry,
        )

        # Ensure any ad_id referenced by deliveries or peer/reference deliveries is in ads_by_id.
        missing_ad_ids = sorted(
            {d.ad_id for d in deliveries + peer_deliveries if d.ad_id not in ads_by_id}
        )
        if missing_ad_ids:
            a_placeholders = ",".join("?" for _ in missing_ad_ids)
            for r in self.db.fetch_all(
                "ads",
                f"SELECT * FROM ads WHERE ad_id IN ({a_placeholders})",
                missing_ad_ids,
            ):
                files = self._split_media_paths(r["media_path"])
                rec = AdCatalogRecord(**r, media_files=files)
                ads_by_id[rec.ad_id] = rec
                registry.register(
                    source_db="ads.sqlite",
                    source_table="ads",
                    source_id=rec.ad_id,
                    reporting_date=None,
                    cutoff_eligible=True,
                )

        return RetrievedCaseEvidence(
            case_id=case_id,
            campaign_id=campaign_id,
            as_of=as_of,
            scopes=scopes,
            ads_by_id=ads_by_id,
            deliveries=deliveries,
            outcome_by_delivery=outcome_by_delivery,
            all_outcomes_by_delivery=all_outcomes_by_delivery,
            pre_cutoff_outcome_history=pre_cutoff_outcome_history,
            secondary_by_delivery=secondary_by_delivery,
            all_secondary_by_delivery=all_secondary_by_delivery,
            active_limits=active_limits,
            ab_test_rows=ab_test_rows,
            video_segments_by_delivery=video_segments_by_delivery,
            peer_deliveries=peer_deliveries,
            peer_scopes_by_id=peer_scopes_by_id,
            peer_outcomes_by_delivery=peer_outcomes,
            peer_secondary_by_delivery=peer_secondary,
            registry=registry,
        )

    def _retrieve_peer_and_refs(
        self,
        *,
        campaign_id: str,
        as_of: str,
        reference_delivery_ids: list[str],
        registry: EvidenceRegistry,
    ) -> tuple[
        list[DeliveryRecord],
        dict[str, CaseScopeRecord],
        dict[str, OutcomeSnapshotRecord],
        dict[str, SecondarySnapshotRecord],
    ]:
        """Fetch campaign-linked peer deliveries and explicitly referenced deliveries safely."""
        peer_ad_rows = self.db.fetch_all(
            "ads",
            "SELECT ad_id FROM ads WHERE campaign_id = ? AND ad_source = 'peer'",
            (campaign_id,),
        )
        peer_ad_ids = [r["ad_id"] for r in peer_ad_rows]

        deliv_rows: list[dict] = []
        if peer_ad_ids:
            placeholders = ",".join("?" for _ in peer_ad_ids)
            deliv_rows.extend(
                self.db.fetch_all(
                    "delivery_report",
                    f"SELECT * FROM delivery_report WHERE ad_id IN ({placeholders}) ORDER BY delivery_id",
                    peer_ad_ids,
                )
            )
        if reference_delivery_ids:
            placeholders = ",".join("?" for _ in reference_delivery_ids)
            deliv_rows.extend(
                self.db.fetch_all(
                    "delivery_report",
                    f"SELECT * FROM delivery_report WHERE delivery_id IN ({placeholders}) ORDER BY delivery_id",
                    reference_delivery_ids,
                )
            )

        peer_deliveries: list[DeliveryRecord] = []
        seen_deliv: set[str] = set()
        for r in deliv_rows:
            rec = DeliveryRecord(**r)
            if rec.delivery_id in seen_deliv:
                continue
            seen_deliv.add(rec.delivery_id)
            is_elig = rec.delivery_date <= as_of
            registry.register(
                source_db="delivery_report.sqlite",
                source_table="delivery_report",
                source_id=rec.delivery_id,
                reporting_date=rec.delivery_date,
                cutoff_eligible=is_elig,
                exclusion_reason=None if is_elig else f"delivery_date {rec.delivery_date} > as_of {as_of}",
            )
            if is_elig:
                peer_deliveries.append(rec)

        if not peer_deliveries:
            return [], {}, {}, {}

        peer_scope_ids = sorted({d.scope_id for d in peer_deliveries})
        s_placeholders = ",".join("?" for _ in peer_scope_ids)
        scope_rows = self.db.fetch_all(
            "case_scopes",
            f"SELECT * FROM case_scopes WHERE scope_id IN ({s_placeholders})",
            peer_scope_ids,
        )
        peer_scopes = {r["scope_id"]: CaseScopeRecord(**r) for r in scope_rows}
        for s in peer_scopes.values():
            registry.register(
                source_db="case_scopes.sqlite",
                source_table="case_scopes",
                source_id=s.scope_id,
                reporting_date=None,
                cutoff_eligible=True,
            )

        p_deliv_ids = [d.delivery_id for d in peer_deliveries]
        d_placeholders = ",".join("?" for _ in p_deliv_ids)

        peer_outcomes: dict[str, OutcomeSnapshotRecord] = {}
        for r in self.db.fetch_all(
            "outcome_reports",
            f"SELECT * FROM outcome_reports WHERE delivery_id IN ({d_placeholders}) "
            "AND stage = 'outcome' ORDER BY delivery_id, reported_on DESC, report_id DESC",
            p_deliv_ids,
        ):
            rec = OutcomeSnapshotRecord(**r)
            if rec.reported_on > as_of:
                registry.register(
                    source_db="outcome_reports.sqlite",
                    source_table="outcome_reports",
                    source_id=rec.report_id,
                    reporting_date=rec.reported_on,
                    cutoff_eligible=False,
                    exclusion_reason=f"reported_on {rec.reported_on} > as_of {as_of}",
                )
                continue
            if rec.delivery_id not in peer_outcomes:
                peer_outcomes[rec.delivery_id] = rec
                registry.register(
                    source_db="outcome_reports.sqlite",
                    source_table="outcome_reports",
                    source_id=rec.report_id,
                    reporting_date=rec.reported_on,
                    cutoff_eligible=True,
                )

        peer_secondary: dict[str, SecondarySnapshotRecord] = {}
        for r in self.db.fetch_all(
            "secondary_reports",
            f"SELECT * FROM secondary_reports WHERE delivery_id IN ({d_placeholders}) "
            "ORDER BY delivery_id, reported_on DESC, report_id DESC",
            p_deliv_ids,
        ):
            rec = SecondarySnapshotRecord(**r)
            if rec.reported_on > as_of:
                registry.register(
                    source_db="secondary_reports.sqlite",
                    source_table="secondary_reports",
                    source_id=rec.report_id,
                    reporting_date=rec.reported_on,
                    cutoff_eligible=False,
                    exclusion_reason=f"reported_on {rec.reported_on} > as_of {as_of}",
                )
                continue
            if rec.delivery_id not in peer_secondary:
                peer_secondary[rec.delivery_id] = rec
                registry.register(
                    source_db="secondary_reports.sqlite",
                    source_table="secondary_reports",
                    source_id=rec.report_id,
                    reporting_date=rec.reported_on,
                    cutoff_eligible=True,
                )

        return peer_deliveries, peer_scopes, peer_outcomes, peer_secondary
