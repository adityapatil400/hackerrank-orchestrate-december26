"""Evidence provenance tracking and temporal cutoff eligibility registry."""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field


class EvidenceProvenance(BaseModel):
    """Provenance metadata for any retrieved or excluded record."""

    source_db: str
    source_table: str
    source_id: str
    reporting_date: str | None = None
    effective_date: str | None = None
    cutoff_date: str
    cutoff_eligible: bool
    exclusion_reason: str | None = None


class EvidenceRegistry(BaseModel):
    """Tracks every retrieved record's origin and as_of cutoff eligibility."""

    cutoff_date: str
    records: list[EvidenceProvenance] = Field(default_factory=list)
    _index: dict[str, EvidenceProvenance] = {}

    def model_post_init(self, __context: object) -> None:
        self._index = {rec.source_id: rec for rec in self.records}

    def register(
        self,
        *,
        source_db: str,
        source_table: str,
        source_id: str,
        reporting_date: str | None,
        cutoff_eligible: bool,
        effective_date: str | None = None,
        exclusion_reason: str | None = None,
    ) -> EvidenceProvenance:
        """Register a record's provenance and return the stored entry."""
        entry = EvidenceProvenance(
            source_db=source_db,
            source_table=source_table,
            source_id=source_id,
            reporting_date=reporting_date,
            effective_date=effective_date,
            cutoff_date=self.cutoff_date,
            cutoff_eligible=cutoff_eligible,
            exclusion_reason=exclusion_reason,
        )
        # Prefer keeping an eligible entry if the same source_id is registered twice.
        existing = self._index.get(source_id)
        if existing is None or (not existing.cutoff_eligible and cutoff_eligible):
            if existing is not None:
                self.records = [r for r in self.records if r.source_id != source_id]
            self.records.append(entry)
            self._index[source_id] = entry
        return self._index[source_id]

    def is_valid_citation(self, source_id: str) -> bool:
        """Return True iff source_id was retrieved and is eligible at cutoff."""
        rec = self._index.get(source_id)
        return bool(rec is not None and rec.cutoff_eligible)

    def get(self, source_id: str) -> EvidenceProvenance | None:
        """Lookup provenance entry by source_id."""
        return self._index.get(source_id)

    def eligible_ids(self) -> set[str]:
        """Return all source_ids eligible on or before cutoff_date."""
        return {r.source_id for r in self.records if r.cutoff_eligible}

    def excluded_ids(self) -> set[str]:
        """Return all source_ids excluded due to temporal cutoff or supersession."""
        return {r.source_id for r in self.records if not r.cutoff_eligible}

    def summary_counts(self) -> dict[Literal["total", "eligible", "excluded"], int]:
        """Return summary counts of registered provenance items."""
        elig = sum(1 for r in self.records if r.cutoff_eligible)
        return {
            "total": len(self.records),
            "eligible": elig,
            "excluded": len(self.records) - elig,
        }
