"""Deterministic loader and cache for all campaign Markdown briefs."""

from __future__ import annotations

import re
from pathlib import Path
from pydantic import BaseModel


class BriefNotFoundError(KeyError):
    """Raised when a requested campaign_id has no matching brief file."""


class CampaignBriefRecord(BaseModel):
    """Structured representation of a campaign brief Markdown document."""

    campaign_id: str
    file_path: str
    title: str
    brand: str
    about: str
    primary_metric_desc: str
    qualifying_outcome_desc: str
    total_budget_usd: float | None = None
    testing_allowance_usd: float | None = None
    decision_deadline_rule: str
    raw_markdown: str


class BriefRetriever:
    """Loads, parses, and caches all campaign briefs under dataset/campaign_briefs/."""

    _CAMPAIGN_ID_RE = re.compile(r"\*\*Campaign ID\*\*\s*`([^`]+)`")
    _BULLET_RE = re.compile(r"^- \*\*([^*]+)\*\*\s*(.+)$", re.MULTILINE)
    _USD_RE = re.compile(r"USD\s+([\d,]+(?:\.\d+)?)", re.IGNORECASE)

    def __init__(self, briefs_dir: str | Path = "dataset/campaign_briefs") -> None:
        self.briefs_dir = Path(briefs_dir)
        self._cache: dict[str, CampaignBriefRecord] = {}

    def load_all(self, force_reload: bool = False) -> dict[str, CampaignBriefRecord]:
        """Load and parse every Markdown brief file into memory."""
        if self._cache and not force_reload:
            return dict(self._cache)

        if not self.briefs_dir.is_dir():
            raise FileNotFoundError(f"Campaign briefs directory not found: {self.briefs_dir}")

        parsed: dict[str, CampaignBriefRecord] = {}
        for path in sorted(self.briefs_dir.glob("*.md")):
            record = self._parse_brief_file(path)
            parsed[record.campaign_id] = record

        self._cache = parsed
        return dict(self._cache)

    def get_brief(self, campaign_id: str) -> CampaignBriefRecord:
        """Retrieve a parsed campaign brief by campaign_id."""
        if not self._cache:
            self.load_all()
        if campaign_id not in self._cache:
            raise BriefNotFoundError(
                f"No campaign brief found for '{campaign_id}' in {self.briefs_dir}"
            )
        return self._cache[campaign_id]

    @classmethod
    def _parse_usd(cls, text: str) -> float | None:
        match = cls._USD_RE.search(text)
        if not match:
            return None
        return float(match.group(1).replace(",", ""))

    @classmethod
    def _extract_section(cls, raw: str, heading: str) -> str:
        pattern = re.compile(
            rf"^##\s+{re.escape(heading)}\s*\n(.*?)(?=^##\s+|\Z)",
            re.MULTILINE | re.DOTALL,
        )
        match = pattern.search(raw)
        return match.group(1).strip() if match else ""

    def _parse_brief_file(self, path: Path) -> CampaignBriefRecord:
        raw = path.read_text(encoding="utf-8")
        lines = raw.splitlines()
        title = lines[0].lstrip("# ").strip() if lines else path.stem
        brand = title.split("·", 1)[0].strip() if "·" in title else path.stem

        cid_match = self._CAMPAIGN_ID_RE.search(raw)
        if not cid_match:
            raise ValueError(f"Missing Campaign ID marker in brief file: {path}")
        campaign_id = cid_match.group(1).strip()

        bullets = {k.strip(): v.strip() for k, v in self._BULLET_RE.findall(raw)}
        about = self._extract_section(raw, "What the campaign is about")

        return CampaignBriefRecord(
            campaign_id=campaign_id,
            file_path=str(path),
            title=title,
            brand=brand,
            about=about,
            primary_metric_desc=bullets.get("Primary metric", ""),
            qualifying_outcome_desc=bullets.get("Qualifying outcome", ""),
            total_budget_usd=self._parse_usd(bullets.get("Total budget", "")),
            testing_allowance_usd=self._parse_usd(bullets.get("Testing allowance", "")),
            decision_deadline_rule=bullets.get("Decision deadline", ""),
            raw_markdown=raw,
        )
