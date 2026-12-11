"""Unit tests for the Adzuna @tool, HTTP robustness, pagination, and deduplication."""

from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import requests

from scout import tools
from scout.schemas import Posting


def _mock_adzuna_response(status_code: int, json_data=None, headers=None, json_raises=False):
    """Build a mock requests.Response without hitting the network."""
    resp = MagicMock()
    resp.status_code = status_code
    resp.headers = headers or {}
    if json_raises:
        resp.json.side_effect = ValueError("Invalid JSON payload")
    else:
        resp.json.return_value = json_data
    return resp


def _sample_raw_item(
    item_id: str = "101",
    title: str = "Data Analyst",
    company: str = "Acme Corp",
    location: str = "Bangalore",
    salary_min: float | None = 800000,
    salary_max: float | None = 1200000,
    predicted: str = "0",
) -> dict:
    return {
        "id": item_id,
        "title": title,
        "company": {"display_name": company},
        "location": {"display_name": location},
        "salary_min": salary_min,
        "salary_max": salary_max,
        "salary_is_predicted": predicted,
        "created": "2026-12-01T10:00:00Z",
        "description": "Analyse SQL and Python datasets for product metrics.",
        "redirect_url": f"https://www.adzuna.in/details/{item_id}",
    }


def test_search_jobs_retries_429_respecting_retry_after_then_succeeds(monkeypatch) -> None:
    monkeypatch.setattr("time.sleep", lambda _: None)
    resp_429 = _mock_adzuna_response(429, headers={"Retry-After": "1"})
    resp_200 = _mock_adzuna_response(
        200,
        json_data={"count": 1, "results": [_sample_raw_item("p1")]},
    )

    with patch("scout.tools.requests.get", side_effect=[resp_429, resp_200]) as mock_get:
        result = tools.search_jobs.invoke(
            {"what": "Data Analyst", "where": "Bangalore", "country": "in"}
        )

    assert mock_get.call_count == 2
    assert result["error"] is None
    assert result["total_count"] == 1
    assert len(result["postings"]) == 1
    assert result["postings"][0]["id"] == "p1"


def test_search_jobs_handles_timeout_with_3_retries(monkeypatch) -> None:
    monkeypatch.setattr("time.sleep", lambda _: None)
    with patch("scout.tools.requests.get", side_effect=requests.Timeout("timed out")) as mock_get:
        result = tools.search_jobs.invoke(
            {"what": "Data Analyst", "where": "Bangalore", "country": "in"}
        )

    assert mock_get.call_count == 3
    assert result["postings"] == []
    assert result["error"] is not None
    assert "timed out" in result["error"].lower()


def test_search_jobs_handles_500_with_3_retries(monkeypatch) -> None:
    monkeypatch.setattr("time.sleep", lambda _: None)
    resp_500 = _mock_adzuna_response(500)
    with patch("scout.tools.requests.get", return_value=resp_500) as mock_get:
        result = tools.search_jobs.invoke(
            {"what": "Data Analyst", "where": "Bangalore", "country": "in"}
        )

    assert mock_get.call_count == 3
    assert result["postings"] == []
    assert "500" in (result["error"] or "")


def test_search_jobs_401_and_403_do_not_retry_or_leak_keys() -> None:
    for status in (401, 403):
        resp_auth = _mock_adzuna_response(status)
        with patch("scout.tools.requests.get", return_value=resp_auth) as mock_get:
            result = tools.search_jobs.invoke(
                {"what": "Data Analyst", "where": "Bangalore", "country": "in"}
            )
        assert mock_get.call_count == 1
        assert result["postings"] == []
        assert str(status) in (result["error"] or "")
        assert "test_mock_adzuna" not in (result["error"] or "")


def test_search_jobs_handles_empty_results_and_bad_json() -> None:
    resp_empty = _mock_adzuna_response(200, json_data={"count": 0, "results": []})
    with patch("scout.tools.requests.get", return_value=resp_empty):
        empty_res = tools.search_jobs.invoke(
            {"what": "Data Analyst", "where": "Bangalore", "country": "in"}
        )
    assert empty_res["postings"] == []
    assert empty_res["error"] is None
    assert "0 postings" in empty_res.get("note", "")

    resp_bad = _mock_adzuna_response(200, json_raises=True)
    with patch("scout.tools.requests.get", return_value=resp_bad):
        bad_res = tools.search_jobs.invoke(
            {"what": "Data Analyst", "where": "Bangalore", "country": "in"}
        )
    assert bad_res["postings"] == []
    assert "malformed json" in (bad_res["error"] or "").lower()


def test_search_jobs_treats_predicted_salary_as_not_disclosed_and_rejects_bad_country() -> None:
    resp_pred = _mock_adzuna_response(
        200,
        json_data={
            "count": 1,
            "results": [_sample_raw_item("p-pred", salary_min=500000, salary_max=700000, predicted="1")],
        },
    )
    with patch("scout.tools.requests.get", return_value=resp_pred):
        res = tools.search_jobs.invoke(
            {"what": "Data Analyst", "where": "Bangalore", "country": "in"}
        )

    posting = res["postings"][0]
    assert posting["salary_is_predicted"] is True
    assert posting["salary_min"] is None
    assert posting["salary_max"] is None
    assert any("predicted" in a.lower() for a in res.get("assumptions", []))

    bad_country = tools.search_jobs.invoke(
        {"what": "Data Analyst", "where": "Narnia", "country": "unknown"}
    )
    assert bad_country["postings"] == []
    assert bad_country["error"] is not None


def test_dedupe_removes_id_and_normalized_composite_duplicates() -> None:
    now = datetime(2026, 12, 1, tzinfo=timezone.utc)
    p1 = Posting(
        id="1",
        title="Data Analyst",
        company="Acme Corp",
        location="Bangalore",
        created=now,
        description="First copy",
        url="https://www.adzuna.in/details/1",
    )
    p1_same_id = Posting(
        id="1",
        title="Data Analyst (Copy)",
        company="Acme Corp",
        location="Bangalore",
        created=now,
        description="Duplicate by id",
        url="https://www.adzuna.in/details/1",
    )
    p1_same_composite = Posting(
        id="2",
        title="  data   analyst ",
        company="acme  corp",
        location="BANGALORE",
        created=now,
        description="Duplicate by normalized (title, company, location)",
        url="https://www.adzuna.in/details/2",
    )
    p2_distinct = Posting(
        id="3",
        title="Senior Data Analyst",
        company="Acme Corp",
        location="Bangalore",
        created=now,
        description="Distinct role",
        url="https://www.adzuna.in/details/3",
    )

    unique, removed = tools.dedupe([p1, p1_same_id, p1_same_composite, p2_distinct])
    assert removed == 2
    assert [p.id for p in unique] == ["1", "3"]


def test_fetch_many_pages_paginates_until_target_and_dedupes() -> None:
    page_1 = _mock_adzuna_response(
        200,
        json_data={
            "count": 4,
            "results": [_sample_raw_item("1"), _sample_raw_item("2", title="BI Analyst")],
        },
    )
    page_2 = _mock_adzuna_response(
        200,
        json_data={
            "count": 4,
            "results": [
                _sample_raw_item("2", title="BI Analyst"),
                _sample_raw_item("3", title="Product Analyst"),
            ],
        },
    )

    with patch("scout.tools.requests.get", side_effect=[page_1, page_2]) as mock_get:
        res = tools.fetch_many_pages(
            what="Data Analyst",
            where="Bangalore",
            country="in",
            target_postings=3,
            max_pages=4,
            results_per_page=2,
        )

    assert mock_get.call_count == 2
    assert res["raw_count"] == 4
    assert res["duplicates_removed"] == 1
    assert len(res["postings"]) == 3
    assert res["errors"] == []
