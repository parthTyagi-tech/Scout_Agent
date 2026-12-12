"""Local git-ignored run cache for zero-cost analysis and brief replays.

Persists raw Adzuna API responses, timestamps, fetched postings, fetch-prefilter
statuses, per-posting extractions, salary decisions, and canonical skill maps under
``run_cache/`` so reruns via ``--use-cache`` cost zero Adzuna calls and zero
extraction LLM calls while reproducing identical metrics from ``run_timestamp``.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from scout import config
from scout.analysis.metrics import compute_analysis_summary
from scout.schemas import (
    ApiQueryMatch,
    CurrencyDecision,
    LocationResolution,
    Posting,
    PostingExtraction,
    QuestionAnswer,
    SalaryDecision,
    SearchPlan,
)


def _safe_cache_slug(cache_key: str) -> str:
    """Convert an arbitrary cache key or thread_id into a safe folder name without regex."""
    cleaned = "".join(
        ch if (ch.isalnum() or ch in ("-", "_")) else "_" for ch in cache_key.strip()
    )
    return cleaned.strip("_") or "default_run"


def _dump_model_or_value(item: Any) -> Any:
    """Serialize Pydantic models and datetimes cleanly for JSON storage."""
    if hasattr(item, "model_dump"):
        return item.model_dump(mode="json")
    if isinstance(item, datetime):
        return item.isoformat()
    if isinstance(item, list):
        return [_dump_model_or_value(x) for x in item]
    if isinstance(item, dict):
        return {str(k): _dump_model_or_value(v) for k, v in item.items()}
    return item


def get_cache_bundle_path(cache_key: str) -> Path:
    """Return the JSON bundle path for a cache key inside ``config.RUN_CACHE_DIR``."""
    slug = _safe_cache_slug(cache_key)
    return Path(config.RUN_CACHE_DIR) / slug / "cache_bundle.json"


def save_run_cache(cache_key: str, state: dict[str, Any]) -> Path:
    """Persist fetched responses, postings, extractions, and decisions under ``run_cache/``."""
    bundle_path = get_cache_bundle_path(cache_key)
    bundle_path.parent.mkdir(parents=True, exist_ok=True)

    run_ts = state.get("run_timestamp") or datetime.now(timezone.utc)
    if isinstance(run_ts, datetime) and run_ts.tzinfo is None:
        run_ts = run_ts.replace(tzinfo=timezone.utc)

    payload: dict[str, Any] = {
        "cache_key": _safe_cache_slug(cache_key),
        "run_timestamp": _dump_model_or_value(run_ts),
        "raw_request": state.get("raw_request", ""),
        "user_id": state.get("user_id", "default_user"),
        "original_role": state.get("original_role") or state.get("role"),
        "original_location": state.get("original_location") or state.get("location"),
        "original_seniority": state.get("original_seniority") or state.get("seniority"),
        "role": state.get("role"),
        "location": state.get("location"),
        "seniority": state.get("seniority"),
        "work_mode": state.get("work_mode"),
        "currency": state.get("currency"),
        "location_resolution": _dump_model_or_value(state.get("location_resolution")),
        "currency_decision": _dump_model_or_value(state.get("currency_decision")),
        "initial_search_plan": _dump_model_or_value(state.get("initial_search_plan")),
        "search_plan": _dump_model_or_value(state.get("search_plan")),
        "plan_approved": bool(state.get("plan_approved", False)),
        "plan_edits": state.get("plan_edits"),
        "raw_adzuna_responses": _dump_model_or_value(state.get("raw_adzuna_responses", [])),
        "all_fetched_postings": _dump_model_or_value(state.get("all_fetched_postings", [])),
        "postings": _dump_model_or_value(state.get("postings", [])),
        "duplicate_postings": _dump_model_or_value(state.get("duplicate_postings", [])),
        "raw_posting_count": int(state.get("raw_posting_count", 0)),
        "duplicates_removed": int(state.get("duplicates_removed", 0)),
        "relevant_posting_ids": list(state.get("relevant_posting_ids", [])),
        "prefilter_irrelevant_ids": list(state.get("prefilter_irrelevant_ids", [])),
        "prefilter_reasons": dict(state.get("prefilter_reasons", {})),
        "market_counts_by_query": dict(state.get("market_counts_by_query", {})),
        "market_total_openings": state.get("market_total_openings"),
        "market_headline_query": state.get("market_headline_query") or "",
        "market_headline_location": state.get("market_headline_location") or "",
        "market_headline_date_range_days": state.get("market_headline_date_range_days"),
        "market_query_details": _dump_model_or_value(state.get("market_query_details", [])),
        "batch_results": _dump_model_or_value(state.get("batch_results", [])),
        "extraction_failed_ids": list(state.get("extraction_failed_ids", [])),
        "salary_decisions": _dump_model_or_value(state.get("salary_decisions", [])),
        "skill_canonical_map": dict(state.get("skill_canonical_map", {})),
        "skill_category_map": dict(state.get("skill_category_map", {})),
        "excluded_role_skills": list(state.get("excluded_role_skills", [])),
        "questions_asked_and_answers": _dump_model_or_value(
            state.get("questions_asked_and_answers", [])
        ),
        "assumptions": list(state.get("assumptions", [])),
        "warnings": list(state.get("warnings", [])),
        "fetch_errors": list(state.get("fetch_errors", [])),
        "retry_count": int(state.get("retry_count", 0)),
        "broadened": list(state.get("broadened", [])),
    }

    bundle_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    latest_index = Path(config.RUN_CACHE_DIR) / "latest.json"
    latest_index.write_text(
        json.dumps(
            {
                "cache_key": payload["cache_key"],
                "bundle_path": str(bundle_path),
                "run_timestamp": payload["run_timestamp"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return bundle_path


def _resolve_bundle_path(cache_key_or_path: str | Path | None) -> Path:
    """Resolve a direct file path, explicit cache key, or ``latest`` pointer."""
    if cache_key_or_path is None or str(cache_key_or_path).strip().lower() == "latest":
        latest_index = Path(config.RUN_CACHE_DIR) / "latest.json"
        if not latest_index.is_file():
            raise FileNotFoundError(
                f"No cached run found at {latest_index}. Run once cleanly before using --use-cache."
            )
        meta = json.loads(latest_index.read_text(encoding="utf-8"))
        bundle_path = Path(meta["bundle_path"])
        if not bundle_path.is_file():
            raise FileNotFoundError(f"Cached bundle missing at {bundle_path}.")
        return bundle_path

    candidate = Path(cache_key_or_path)
    if candidate.is_file():
        return candidate
    if candidate.is_dir() and (candidate / "cache_bundle.json").is_file():
        return candidate / "cache_bundle.json"

    by_key = get_cache_bundle_path(str(cache_key_or_path))
    if not by_key.is_file():
        raise FileNotFoundError(f"No cache bundle found for key '{cache_key_or_path}' at {by_key}.")
    return by_key


def load_run_cache(cache_key_or_path: str | Path | None = None) -> dict[str, Any]:
    """Load and validate a persisted run cache bundle back into typed Python/Pydantic objects."""
    bundle_path = _resolve_bundle_path(cache_key_or_path)
    raw = json.loads(bundle_path.read_text(encoding="utf-8"))

    run_ts_raw = raw.get("run_timestamp")
    run_timestamp = (
        datetime.fromisoformat(run_ts_raw)
        if isinstance(run_ts_raw, str) and run_ts_raw
        else datetime.now(timezone.utc)
    )
    if run_timestamp.tzinfo is None:
        run_timestamp = run_timestamp.replace(tzinfo=timezone.utc)

    loc_res = (
        LocationResolution.model_validate(raw["location_resolution"])
        if raw.get("location_resolution")
        else None
    )
    cur_dec = (
        CurrencyDecision.model_validate(raw["currency_decision"])
        if raw.get("currency_decision")
        else None
    )
    plan = SearchPlan.model_validate(raw["search_plan"]) if raw.get("search_plan") else None
    init_plan = (
        SearchPlan.model_validate(raw["initial_search_plan"])
        if raw.get("initial_search_plan")
        else None
    )
    raw_adzuna = list(raw.get("raw_adzuna_responses", []))
    raw_details = raw.get("market_query_details") or []
    query_details: list[ApiQueryMatch] = []
    if raw_details:
        query_details = [ApiQueryMatch.model_validate(item) for item in raw_details]
    else:
        for idx, resp in enumerate(raw_adzuna):
            q_str = str(resp.get("query") or "").strip()
            if q_str and (resp.get("error") is None or int(resp.get("total_count") or 0) > 0):
                query_details.append(
                    ApiQueryMatch(
                        query=q_str,
                        location=str(resp.get("where") or ""),
                        country_code=str(resp.get("country") or ""),
                        date_range_days=int(resp.get("max_days_old") or (plan.date_range_days if plan else 30)),
                        page=int(resp.get("page") or 1),
                        total_count=int(resp.get("total_count") or 0),
                        returned_count=int(resp.get("returned_count") or 0),
                        fetched_at=str(resp.get("fetched_at") or raw.get("run_timestamp") or ""),
                        is_initial_primary=(idx == 0),
                        retry_step=int(resp.get("retry_step") or 0),
                    )
                )

    return {
        "cache_key": raw.get("cache_key", "cached_run"),
        "cache_bundle_path": str(bundle_path),
        "run_timestamp": run_timestamp,
        "raw_request": raw.get("raw_request", ""),
        "user_id": raw.get("user_id", "default_user"),
        "original_role": raw.get("original_role") or raw.get("role"),
        "original_location": raw.get("original_location") or raw.get("location"),
        "original_seniority": raw.get("original_seniority") or raw.get("seniority"),
        "role": raw.get("role"),
        "location": raw.get("location"),
        "seniority": raw.get("seniority"),
        "work_mode": raw.get("work_mode"),
        "currency": raw.get("currency"),
        "location_resolution": loc_res,
        "currency_decision": cur_dec,
        "initial_search_plan": init_plan,
        "search_plan": plan,
        "plan_approved": bool(raw.get("plan_approved", False)),
        "plan_edits": raw.get("plan_edits"),
        "raw_adzuna_responses": raw_adzuna,
        "all_fetched_postings": [
            Posting.model_validate(item) for item in raw.get("all_fetched_postings", [])
        ],
        "postings": [Posting.model_validate(item) for item in raw.get("postings", [])],
        "duplicate_postings": [
            Posting.model_validate(item) for item in raw.get("duplicate_postings", [])
        ],
        "raw_posting_count": int(raw.get("raw_posting_count", 0)),
        "duplicates_removed": int(raw.get("duplicates_removed", 0)),
        "relevant_posting_ids": list(raw.get("relevant_posting_ids", [])),
        "prefilter_irrelevant_ids": list(raw.get("prefilter_irrelevant_ids", [])),
        "prefilter_reasons": dict(raw.get("prefilter_reasons", {})),
        "market_counts_by_query": dict(raw.get("market_counts_by_query", {})),
        "market_total_openings": (
            query_details[0].total_count
            if raw.get("market_headline_query", "") == "" and query_details
            else raw.get("market_total_openings")
        ),
        "market_headline_query": raw.get("market_headline_query") or (query_details[0].query if query_details else ""),
        "market_headline_location": raw.get("market_headline_location") or (query_details[0].location if query_details else ""),
        "market_headline_date_range_days": raw.get("market_headline_date_range_days") or (query_details[0].date_range_days if query_details else None),
        "market_query_details": query_details,
        "batch_results": [
            PostingExtraction.model_validate(item) for item in raw.get("batch_results", [])
        ],
        "extraction_failed_ids": list(raw.get("extraction_failed_ids", [])),
        "salary_decisions": [
            SalaryDecision.model_validate(item) for item in raw.get("salary_decisions", [])
        ],
        "skill_canonical_map": dict(raw.get("skill_canonical_map", {})),
        "skill_category_map": dict(raw.get("skill_category_map", {})),
        "excluded_role_skills": list(raw.get("excluded_role_skills", [])),
        "questions_asked_and_answers": [
            QuestionAnswer.model_validate(item)
            for item in raw.get("questions_asked_and_answers", [])
        ],
        "assumptions": list(raw.get("assumptions", [])),
        "warnings": list(raw.get("warnings", [])),
        "fetch_errors": list(raw.get("fetch_errors", [])),
        "retry_count": int(raw.get("retry_count", 0)),
        "broadened": list(raw.get("broadened", [])),
    }


def replay_cached_analysis(cache_key_or_path: str | Path | None = None) -> dict[str, Any]:
    """Recompute deterministic AnalysisSummary from cached data with zero network/LLM calls.

    Always uses the cached ``run_timestamp`` as ``reference_time`` so recency and
    median-age metrics remain bit-for-bit reproducible on any future replay date.
    """
    cached = load_run_cache(cache_key_or_path)
    postings: list[Posting] = cached["postings"]
    extractions: list[PostingExtraction] = cached["batch_results"]
    salary_decisions: list[SalaryDecision] = cached["salary_decisions"]
    canonical_map: dict[str, str] = cached["skill_canonical_map"]

    currency_decision: CurrencyDecision | None = cached.get("currency_decision")
    target_currency = (
        currency_decision.currency_code
        if currency_decision is not None
        else (cached.get("currency") or "USD")
    )
    total_fetched = int(cached.get("raw_posting_count") or len(postings))
    duplicates_removed = int(cached.get("duplicates_removed") or 0)

    summary = compute_analysis_summary(
        postings=postings,
        extractions=extractions,
        salary_decisions=salary_decisions,
        canonical_map=canonical_map,
        target_currency=target_currency,
        total_fetched=total_fetched,
        duplicates_removed=duplicates_removed,
        reference_time=cached["run_timestamp"],
        prefilter_irrelevant_ids=cached["prefilter_irrelevant_ids"],
        market_counts_by_query=cached["market_counts_by_query"],
        market_total_openings=cached["market_total_openings"],
        market_headline_query=cached.get("market_headline_query") or "",
        market_headline_location=cached.get("market_headline_location") or "",
        market_headline_date_range_days=cached.get("market_headline_date_range_days"),
        market_query_details=cached.get("market_query_details"),
        warnings=cached.get("warnings"),
        category_map=cached.get("skill_category_map"),
        excluded_skills=set(cached.get("excluded_role_skills") or []),
    )
    cached["analysis_summary"] = summary
    cached["postings_analysed"] = summary.relevant_postings
    return cached
