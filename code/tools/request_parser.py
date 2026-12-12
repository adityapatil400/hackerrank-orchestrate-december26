"""CSV request parser and deterministic directive extractor for GrowthOrbit AI."""

from __future__ import annotations

import re
from datetime import date
from pathlib import Path
from typing import Literal

import pandas as pd
from pydantic import BaseModel, Field, field_validator


class SharedCapDirective(BaseModel):
    """Represents a multi-ad shared spend cap stated in question text."""

    ad_ids: list[str]
    max_spend_usd: float
    effective_on: str | None = None


class ParsedDirectives(BaseModel):
    """Structured directives extracted deterministically from request question text."""

    question_ad_contributions: dict[str, float] = Field(default_factory=dict)
    shared_cap: SharedCapDirective | None = None
    min_confirmed_outcomes: int | None = None
    full_budget_reservations_only: bool = False
    reference_delivery_ids: list[str] = Field(default_factory=list)
    mentioned_ad_ids: list[str] = Field(default_factory=list)
    requires_creative_inspection: bool = False
    requires_ab_analysis: bool = False
    requires_test_proposal: bool = False
    requires_what_if: bool = False
    references_peer_benchmark: bool = False


class MarketingRequestRecord(BaseModel):
    """Validated request row matching marketing_requests.csv / sample_marketing_requests.csv."""

    case_id: str
    campaign_id: str
    question: str
    as_of: str
    decision_deadline: str
    budget_usd: float = Field(ge=0.0)
    objective: Literal["cost_per_outcome", "net_value", "max_confirmed_outcomes"]
    success_event: str
    outcome_value_usd: float | None = None
    incentive_cost_usd: float | None = None
    secondary_metric: str
    secondary_operator: Literal["<=", ">="]
    secondary_limit_pct: float
    directives: ParsedDirectives = Field(default_factory=ParsedDirectives)

    @field_validator("as_of", "decision_deadline")
    @classmethod
    def _validate_iso_date(cls, value: str) -> str:
        date.fromisoformat(value)
        return value


class RequestParser:
    """Loads, validates, and extracts deterministic directives from request CSVs."""

    REQUIRED_COLUMNS: tuple[str, ...] = (
        "case_id",
        "campaign_id",
        "question",
        "as_of",
        "decision_deadline",
        "budget_usd",
        "objective",
        "success_event",
        "outcome_value_usd",
        "incentive_cost_usd",
        "secondary_metric",
        "secondary_operator",
        "secondary_limit_pct",
    )

    _AD_CONTRIB_RE = re.compile(
        r"\$(\d+(?:\.\d+)?)\s+(?:per\s+qualifying\s+(?:unit|order)\s+)?for\s+(ad_\d+)",
        re.IGNORECASE,
    )
    _CONTRIB_TERM_DATE_RE = re.compile(
        r"signed contribution terms published and effective on (\d{4}-\d{2}-\d{2})",
        re.IGNORECASE,
    )
    _SHARED_CAP_ADS_RE = re.compile(
        r"shared cap covers\s+(ad_\d+)\s+and\s+(ad_\d+)",
        re.IGNORECASE,
    )
    _SHARED_CAP_VAL_RE = re.compile(
        r"shared cap published and effective on (\d{4}-\d{2}-\d{2})\s+(?:was|is)\s+\$(\d+(?:\.\d+)?)",
        re.IGNORECASE,
    )
    _MIN_OUTCOMES_RE = re.compile(
        r"require at least\s+(\d+)\s+confirmed outcomes",
        re.IGNORECASE,
    )
    _DELIVERY_REF_RE = re.compile(r"\bdelivery_\d+\b")
    _AD_REF_RE = re.compile(r"\bad_\d+\b")

    _CREATIVE_HINTS = (
        "video",
        "opening",
        "image",
        "photo",
        "still",
        "copy",
        "caption",
        "cta",
        "timestamp",
        "scene",
        "creative",
        "shot",
        "frame",
    )
    _AB_HINTS = ("a/b", "comparison", "compare", "arms", "control", "treatment")
    _TEST_PROPOSAL_HINTS = (
        "propose",
        "follow-up",
        "future test",
        "test next",
        "recommend a",
        "test slot",
        "worth testing",
    )
    _WHAT_IF_HINTS = (
        "if ",
        "one more",
        "additional",
        "stress-test",
        "tolerate",
        "beat it",
        "reversed",
        "fewer",
    )
    _PEER_HINTS = ("peer", "similar company", "past campaign", "benchmark")

    @classmethod
    def load_requests(cls, csv_path: str | Path) -> list[MarketingRequestRecord]:
        """Read and validate all rows from a marketing requests CSV using Pandas."""
        path = Path(csv_path)
        if not path.is_file():
            raise FileNotFoundError(f"Marketing requests CSV not found: {path}")

        df = pd.read_csv(path, dtype=str, keep_default_na=False)
        missing_cols = [c for c in cls.REQUIRED_COLUMNS if c not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing required CSV columns in {path}: {missing_cols}")

        records: list[MarketingRequestRecord] = []
        seen_ids: set[str] = set()
        for row in df.to_dict(orient="records"):
            case_id = str(row["case_id"]).strip()
            if not case_id:
                raise ValueError(f"Empty case_id encountered in {path}")
            if case_id in seen_ids:
                raise ValueError(f"Duplicate case_id '{case_id}' in {path}")
            seen_ids.add(case_id)

            as_of = str(row["as_of"]).strip()
            question = str(row["question"])
            ov_raw = str(row["outcome_value_usd"]).strip()
            ic_raw = str(row["incentive_cost_usd"]).strip()

            records.append(
                MarketingRequestRecord(
                    case_id=case_id,
                    campaign_id=str(row["campaign_id"]).strip(),
                    question=question,
                    as_of=as_of,
                    decision_deadline=str(row["decision_deadline"]).strip(),
                    budget_usd=float(row["budget_usd"]),
                    objective=str(row["objective"]).strip(),  # type: ignore[arg-type]
                    success_event=str(row["success_event"]).strip(),
                    outcome_value_usd=float(ov_raw) if ov_raw != "" else None,
                    incentive_cost_usd=float(ic_raw) if ic_raw != "" else None,
                    secondary_metric=str(row["secondary_metric"]).strip(),
                    secondary_operator=str(row["secondary_operator"]).strip(),  # type: ignore[arg-type]
                    secondary_limit_pct=float(row["secondary_limit_pct"]),
                    directives=cls.extract_directives(question, as_of),
                )
            )
        return records

    @classmethod
    def load_request_map(cls, csv_path: str | Path) -> dict[str, MarketingRequestRecord]:
        """Return validated requests indexed by case_id."""
        return {req.case_id: req for req in cls.load_requests(csv_path)}

    @classmethod
    def extract_directives(cls, question: str, as_of: str) -> ParsedDirectives:
        """Deterministically extract structured directives from question text."""
        q_lower = question.lower()

        # Per-ad signed contributions in question (only when effective <= as_of if dated).
        ad_contribs: dict[str, float] = {}
        term_date_m = cls._CONTRIB_TERM_DATE_RE.search(question)
        term_effective = term_date_m is None or term_date_m.group(1) <= as_of
        if term_effective:
            for val_str, ad_id in cls._AD_CONTRIB_RE.findall(question):
                ad_contribs[ad_id] = float(val_str)

        # Shared cap across two ads (select latest dated cap <= as_of).
        shared_cap: SharedCapDirective | None = None
        ads_m = cls._SHARED_CAP_ADS_RE.search(question)
        if ads_m:
            cap_matches = [
                (eff_dt, float(val_str))
                for eff_dt, val_str in cls._SHARED_CAP_VAL_RE.findall(question)
                if eff_dt <= as_of
            ]
            if cap_matches:
                cap_matches.sort(key=lambda item: item[0], reverse=True)
                latest_dt, latest_val = cap_matches[0]
                shared_cap = SharedCapDirective(
                    ad_ids=[ads_m.group(1), ads_m.group(2)],
                    max_spend_usd=latest_val,
                    effective_on=latest_dt,
                )

        min_out_m = cls._MIN_OUTCOMES_RE.search(question)
        min_confirmed = int(min_out_m.group(1)) if min_out_m else None

        return ParsedDirectives(
            question_ad_contributions=ad_contribs,
            shared_cap=shared_cap,
            min_confirmed_outcomes=min_confirmed,
            full_budget_reservations_only="reservations are full-budget alternatives" in q_lower,
            reference_delivery_ids=sorted(set(cls._DELIVERY_REF_RE.findall(question))),
            mentioned_ad_ids=sorted(set(cls._AD_REF_RE.findall(question))),
            requires_creative_inspection=any(h in q_lower for h in cls._CREATIVE_HINTS),
            requires_ab_analysis=any(h in q_lower for h in cls._AB_HINTS),
            requires_test_proposal=any(h in q_lower for h in cls._TEST_PROPOSAL_HINTS),
            requires_what_if=any(h in q_lower for h in cls._WHAT_IF_HINTS),
            references_peer_benchmark=any(h in q_lower for h in cls._PEER_HINTS),
        )
