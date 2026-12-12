"""Read-only document loader for GrowthOrbit AI RAG knowledge sources."""

from __future__ import annotations

import hashlib
import re
import sqlite3
from datetime import date
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field


SourceType = Literal["campaign_brief", "creative_guideline", "measurement_definition"]


class RagDocument(BaseModel):
    """Single source document loaded for chunking and indexing."""

    document_id: str
    document_name: str
    source_type: SourceType
    campaign_id: str | None = None
    reported_on: str | None = None
    file_path: str
    content: str = Field(min_length=1)


class DocumentLoader:
    """Loads campaign briefs, guidelines, and qualitative measurement definitions read-only."""

    _CAMPAIGN_ID_RE = re.compile(r"\*\*Campaign ID\*\*\s*`([^`]+)`")

    def __init__(self, dataset_dir: str | Path = "dataset", repo_root: str | Path = ".") -> None:
        self.dataset_dir = Path(dataset_dir)
        self.repo_root = Path(repo_root)

    def load_campaign_briefs(self) -> list[RagDocument]:
        """Load all campaign briefs under dataset/campaign_briefs/*.md without modifying them."""
        briefs_dir = self.dataset_dir / "campaign_briefs"
        if not briefs_dir.is_dir():
            return []

        docs: list[RagDocument] = []
        for path in sorted(briefs_dir.glob("*.md")):
            text = path.read_text(encoding="utf-8").strip()
            if not text:
                continue
            m = self._CAMPAIGN_ID_RE.search(text)
            cid = m.group(1).strip() if m else None
            docs.append(
                RagDocument(
                    document_id=f"brief::{path.name}",
                    document_name=path.name,
                    source_type="campaign_brief",
                    campaign_id=cid,
                    file_path=str(path),
                    content=text,
                )
            )
        return docs

    def load_guidelines(self) -> list[RagDocument]:
        """Load repository creative and output guidelines (non-numeric reference docs)."""
        candidates = [
            ("problem_statement.md", self.repo_root / "problem_statement.md"),
            ("output_json.md", self.dataset_dir / "output_json.md"),
        ]
        docs: list[RagDocument] = []
        for name, path in candidates:
            if not path.is_file():
                continue
            text = path.read_text(encoding="utf-8").strip()
            if not text:
                continue
            docs.append(
                RagDocument(
                    document_id=f"guideline::{name}",
                    document_name=name,
                    source_type="creative_guideline",
                    campaign_id=None,
                    file_path=str(path),
                    content=text,
                )
            )
        return docs

    def load_measurement_definitions(self) -> list[RagDocument]:
        """Load qualitative measurement definitions with earliest reported_on provenance."""
        outcome_db = (self.dataset_dir / "outcome_reports.sqlite").resolve()
        deliv_db = (self.dataset_dir / "delivery_report.sqlite").resolve()
        ads_db = (self.dataset_dir / "ads.sqlite").resolve()
        if not (outcome_db.is_file() and deliv_db.is_file() and ads_db.is_file()):
            return []

        conn = sqlite3.connect("file::memory:?mode=memory", uri=True)
        try:
            conn.execute('ATTACH DATABASE ? AS "or_"', (f"{outcome_db.as_uri()}?mode=ro",))
            conn.execute('ATTACH DATABASE ? AS "dr"', (f"{deliv_db.as_uri()}?mode=ro",))
            conn.execute('ATTACH DATABASE ? AS "ads"', (f"{ads_db.as_uri()}?mode=ro",))
            conn.execute("PRAGMA query_only = ON;")
            rows = conn.execute(
                """
                SELECT a.campaign_id,
                       o.event,
                       o.measurement_definition,
                       MIN(o.reported_on) AS first_reported_on
                FROM or_.outcome_reports o
                JOIN dr.delivery_report d ON o.delivery_id = d.delivery_id
                JOIN ads.ads a ON d.ad_id = a.ad_id
                WHERE o.measurement_definition IS NOT NULL
                  AND TRIM(o.measurement_definition) != ''
                  AND a.ad_source = 'campaign'
                GROUP BY a.campaign_id, o.event, o.measurement_definition
                ORDER BY a.campaign_id, first_reported_on, o.event, o.measurement_definition
                """
            ).fetchall()
        finally:
            conn.close()

        docs: list[RagDocument] = []
        for cid, event, mdef, first_rep in rows:
            rep_str = str(first_rep).strip() if first_rep is not None else ""
            if rep_str:
                date.fromisoformat(rep_str)
            clean_def = mdef.strip()
            digest = hashlib.sha256(f"{cid}|{event}|{rep_str}|{clean_def}".encode("utf-8")).hexdigest()[:10]
            body = (
                f"# Measurement Definition for {cid} ({event})\n\n"
                f"Reported on: {rep_str or 'unknown'}\n"
                f"Event `{event}`: {clean_def}"
            )
            docs.append(
                RagDocument(
                    document_id=f"measurement_defs::{cid}::{event}::{digest}",
                    document_name=f"{cid}_{event}_measurement_definition.md",
                    source_type="measurement_definition",
                    campaign_id=cid,
                    reported_on=rep_str or None,
                    file_path=str(outcome_db),
                    content=body,
                )
            )
        return docs

    def load_all(self, include_measurement_definitions: bool = True) -> list[RagDocument]:
        """Load all configured knowledge documents safely."""
        docs = self.load_campaign_briefs() + self.load_guidelines()
        if include_measurement_definitions:
            docs.extend(self.load_measurement_definitions())
        return docs
