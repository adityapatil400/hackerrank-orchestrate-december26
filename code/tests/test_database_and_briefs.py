"""Tests for DatabaseManager, BriefRetriever, and RequestParser."""

from __future__ import annotations

import pytest

from tools.brief_retriever import BriefNotFoundError, BriefRetriever
from tools.database_manager import DatabaseError, DatabaseManager
from tools.request_parser import RequestParser


def test_database_manager_validates_all_eight_dbs() -> None:
    db = DatabaseManager("dataset")
    paths = db.validate_all_databases()
    assert len(paths) == 8
    for path in paths.values():
        assert path.is_file()


def test_database_manager_read_only_blocks_writes() -> None:
    db = DatabaseManager("dataset")
    with db.connect("ads") as conn:
        with pytest.raises(Exception):
            conn.execute("DELETE FROM ads WHERE ad_id = 'ad_01'")
    with db.connect_attached(["ads"]) as conn:
        with pytest.raises(Exception):
            conn.execute("DELETE FROM ads.ads WHERE ad_id = 'ad_01'")


def test_database_manager_missing_db_and_bad_sql_errors(tmp_path) -> None:
    missing_db = DatabaseManager(tmp_path)
    with pytest.raises(DatabaseError, match="Missing SQLite database"):
        missing_db.get_db_path("ads")

    real_db = DatabaseManager("dataset")
    with pytest.raises(DatabaseError, match="Unknown database"):
        real_db.get_db_path("nonexistent")

    with pytest.raises(DatabaseError, match="Query failed"):
        real_db.fetch_all("ads", "SELECT * FROM nonexistent_table WHERE ad_id = ?", ("ad_01",))


def test_database_manager_parameterized_query() -> None:
    db = DatabaseManager("dataset")
    row = db.fetch_one("ads", "SELECT ad_id, brand FROM ads WHERE ad_id = ?", ("ad_12",))
    assert row is not None
    assert row["ad_id"] == "ad_12"
    assert row["brand"] == "Starbucks"


def test_brief_retriever_loads_and_caches_all_30_briefs() -> None:
    retriever = BriefRetriever("dataset/campaign_briefs")
    briefs = retriever.load_all()
    assert len(briefs) == 30
    for i in range(1, 31):
        cid = f"campaign_{i:02d}"
        brief = retriever.get_brief(cid)
        assert brief.campaign_id == cid
        assert brief.primary_metric_desc
        assert brief.qualifying_outcome_desc
        assert brief.total_budget_usd is not None and brief.total_budget_usd > 0

    with pytest.raises(BriefNotFoundError):
        retriever.get_brief("campaign_999")


def test_request_parser_loads_scored_and_sample_csvs() -> None:
    scored = RequestParser.load_requests("dataset/marketing_requests.csv")
    sample = RequestParser.load_requests("dataset/sample_marketing_requests.csv")
    assert len(scored) == 500
    assert len(sample) == 37
    assert len({r.case_id for r in scored}) == 500
    assert len({r.case_id for r in sample}) == 37
    assert set(r.case_id for r in scored).isdisjoint(r.case_id for r in sample)


def test_request_parser_extracts_directives_accurately() -> None:
    scored = RequestParser.load_request_map("dataset/marketing_requests.csv")

    # Per-ad signed contribution terms in question (Mode 2 net_value)
    c36 = scored["case_36"]
    assert c36.directives.question_ad_contributions == {"ad_09": 22.0, "ad_11": 25.0}

    # Shared cap in question (latest effective <= as_of)
    c82 = scored["case_82"]
    assert c82.directives.shared_cap is not None
    assert c82.directives.shared_cap.ad_ids == ["ad_135", "ad_136"]
    assert c82.directives.shared_cap.max_spend_usd == 110.0
    assert c82.directives.shared_cap.effective_on == "2026-10-05"

    # Minimum confirmed outcomes directive
    c43 = scored["case_43"]
    assert c43.directives.min_confirmed_outcomes == 9

    # Explicit delivery reference
    c46 = scored["case_46"]
    assert "delivery_1963" in c46.directives.reference_delivery_ids
