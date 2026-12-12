"""Adzuna Jobs API LangChain tool, multi-page fetcher, and deduplicator.

Exposes ``search_jobs`` decorated with ``@tool`` so an LLM with bound tools
can invoke Adzuna searches using a country code resolved upstream by the cheap
LLM (never via hardcoded country tables). All HTTP calls enforce timeouts,
exponential backoff with ``Retry-After`` support, safe error isolation, and
strict secret hygiene (credentials are never logged or embedded in errors).
"""

from __future__ import annotations

from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any

import requests
from langchain_core.tools import tool
from pydantic import BaseModel, Field, ValidationError
from tenacity import retry, retry_if_exception_type, stop_after_attempt

from scout import config
from scout.llm import get_usage_tracker
from scout.schemas import Posting


class _RetryableAdzunaError(Exception):
    """Transient HTTP or network error eligible for tenacity retry."""

    def __init__(self, message: str, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


class _NonRetryableAdzunaError(Exception):
    """Fatal Adzuna API error (e.g. 401/403 auth or 400/404 invalid country)."""


def _parse_retry_after(header_value: str | None) -> float | None:
    """Parse an HTTP Retry-After header (seconds or HTTP-date) without regex."""
    if not header_value:
        return None
    stripped = header_value.strip()
    if not stripped:
        return None

    try:
        seconds = float(stripped)
        return max(0.0, seconds)
    except ValueError:
        pass

    try:
        target_dt = parsedate_to_datetime(stripped)
        if target_dt.tzinfo is None:
            target_dt = target_dt.replace(tzinfo=timezone.utc)
        delta = (target_dt - datetime.now(timezone.utc)).total_seconds()
        return max(0.0, delta)
    except (TypeError, ValueError):
        return None


def _wait_respecting_retry_after(retry_state: Any) -> float:
    """Use server Retry-After when available, else bounded exponential backoff."""
    outcome = getattr(retry_state, "outcome", None)
    exc = outcome.exception() if outcome is not None else None
    if isinstance(exc, _RetryableAdzunaError) and exc.retry_after is not None:
        return float(min(exc.retry_after, config.ADZUNA_RETRY_MAX_WAIT_SECONDS))

    attempt = max(1, int(getattr(retry_state, "attempt_number", 1)))
    backoff = config.ADZUNA_RETRY_MIN_WAIT_SECONDS * (2 ** (attempt - 1))
    return float(min(backoff, config.ADZUNA_RETRY_MAX_WAIT_SECONDS))


def _is_valid_country_code(country: str) -> bool:
    """Check 2-letter ASCII country-code shape without a hardcoded country table."""
    cleaned = country.strip().lower()
    return len(cleaned) == 2 and cleaned.isalpha() and cleaned.isascii()


def _parse_created_timestamp(raw_created: Any) -> datetime:
    """Parse an Adzuna ISO-8601 timestamp using datetime.fromisoformat."""
    if isinstance(raw_created, datetime):
        return raw_created if raw_created.tzinfo else raw_created.replace(tzinfo=timezone.utc)
    if isinstance(raw_created, str) and raw_created.strip():
        try:
            parsed = datetime.fromisoformat(raw_created.strip())
            return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
        except ValueError:
            pass
    return datetime.now(timezone.utc)


def _is_predicted_flag(raw_value: Any) -> bool:
    """Interpret Adzuna's salary_is_predicted flag across bool, int, or str values."""
    if isinstance(raw_value, bool):
        return raw_value
    if isinstance(raw_value, (int, float)):
        return raw_value != 0
    if isinstance(raw_value, str):
        return raw_value.strip().lower() in ("1", "true", "yes")
    return False


def _to_optional_float(raw_value: Any) -> float | None:
    """Safely convert numeric salary fields to non-negative float or None."""
    if raw_value is None or raw_value == "":
        return None
    try:
        number = float(raw_value)
        return number if number >= 0 else None
    except (TypeError, ValueError):
        return None


def _normalize_adzuna_item(
    item: dict[str, Any],
    fallback_location: str,
    *,
    query_variant: str | None = None,
) -> Posting | None:
    """Map one raw Adzuna JSON result into a validated Posting model.

    Predicted salaries (``salary_is_predicted`` truthy) are recorded with
    ``salary_is_predicted=True`` and ``salary_min=None, salary_max=None`` so
    they are never treated as disclosed compensation. Currency and salary period
    are intentionally left unresolved for the cheap-LLM normalisation step.
    """
    raw_id = item.get("id")
    raw_title = str(item.get("title") or "").strip()
    raw_url = item.get("redirect_url")
    if not raw_id or not raw_title or not raw_url:
        return None

    company_obj = item.get("company") if isinstance(item.get("company"), dict) else {}
    company_name = str(company_obj.get("display_name") or "").strip() or "Unknown"

    location_obj = item.get("location") if isinstance(item.get("location"), dict) else {}
    location_name = (
        str(location_obj.get("display_name") or "").strip()
        or fallback_location.strip()
        or "Unspecified"
    )

    is_predicted = _is_predicted_flag(item.get("salary_is_predicted"))
    if is_predicted:
        # Assessment rule: treat Adzuna predicted salaries as NOT disclosed.
        salary_min: float | None = None
        salary_max: float | None = None
    else:
        salary_min = _to_optional_float(item.get("salary_min"))
        salary_max = _to_optional_float(item.get("salary_max"))
        if salary_min is not None and salary_max is not None and salary_max < salary_min:
            salary_min, salary_max = salary_max, salary_min

    try:
        return Posting(
            id=str(raw_id),
            title=raw_title,
            company=company_name,
            location=location_name,
            salary_min=salary_min,
            salary_max=salary_max,
            salary_is_predicted=is_predicted,
            salary_currency=None,
            salary_period="unknown",
            created=_parse_created_timestamp(item.get("created")),
            description=str(item.get("description") or "").strip(),
            url=raw_url,
            source="adzuna",
            query_variant=query_variant.strip() if query_variant else None,
        )
    except ValidationError:
        return None


@retry(
    retry=retry_if_exception_type(_RetryableAdzunaError),
    stop=stop_after_attempt(config.ADZUNA_HTTP_MAX_RETRIES),
    wait=_wait_respecting_retry_after,
    reraise=True,
)
def _request_adzuna_page(url: str, params: dict[str, Any]) -> dict[str, Any]:
    """Execute one Adzuna GET request with timeout and tenacity retry handling."""
    try:
        response = requests.get(
            url,
            params=params,
            timeout=config.ADZUNA_TIMEOUT_SECONDS,
        )
    except requests.Timeout as exc:
        raise _RetryableAdzunaError("Adzuna request timed out.") from exc
    except requests.RequestException as exc:
        # Never embed str(exc) because requests may include query params with keys.
        raise _RetryableAdzunaError(
            f"Network error contacting Adzuna ({type(exc).__name__})."
        ) from exc

    status = response.status_code
    if status in (401, 403):
        raise _NonRetryableAdzunaError(
            f"Adzuna authentication failed (HTTP {status}). "
            "Check ADZUNA_APP_ID and ADZUNA_APP_KEY in your .env file."
        )
    if status == 429:
        retry_after = _parse_retry_after(response.headers.get("Retry-After"))
        raise _RetryableAdzunaError(
            "Adzuna rate limit reached (HTTP 429).",
            retry_after=retry_after,
        )
    if status >= 500:
        raise _RetryableAdzunaError(f"Adzuna server error (HTTP {status}).")
    if status >= 400:
        raise _NonRetryableAdzunaError(
            f"Adzuna rejected the search request (HTTP {status}). "
            "Verify that the country code and query parameters are valid."
        )

    try:
        payload = response.json()
    except ValueError as exc:
        raise _NonRetryableAdzunaError("Adzuna returned malformed JSON.") from exc

    if not isinstance(payload, dict):
        raise _NonRetryableAdzunaError("Adzuna returned an unexpected JSON structure.")

    return payload


def _fetch_single_page(
    *,
    what: str,
    where: str,
    country: str,
    max_days_old: int = config.ADZUNA_DEFAULT_MAX_DAYS_OLD,
    page: int = 1,
    results_per_page: int = config.ADZUNA_RESULTS_PER_PAGE,
    full_time_only: bool = False,
) -> tuple[list[Posting], int, str | None, str | None, list[str]]:
    """Fetch and normalize one Adzuna page into Posting models."""
    assumptions: list[str] = []

    if not _is_valid_country_code(country):
        assumptions.append(
            "Rejected unclear or non-ISO country code without guessing a default."
        )
        return (
            [],
            0,
            f"Unsupported or unclear country code '{country}'. "
            "A valid 2-letter Adzuna country code must be resolved first.",
            None,
            assumptions,
        )

    country_code = country.strip().lower()
    safe_page = max(1, int(page))
    safe_rpp = max(1, min(int(results_per_page), config.ADZUNA_RESULTS_PER_PAGE))
    safe_days = max(1, int(max_days_old))

    url = f"{config.ADZUNA_BASE_URL}/{country_code}/search/{safe_page}"
    params: dict[str, Any] = {
        "app_id": config.ADZUNA_APP_ID,
        "app_key": config.ADZUNA_APP_KEY,
        "what": what.strip(),
        "results_per_page": safe_rpp,
        "max_days_old": safe_days,
        "content-type": "application/json",
    }
    if where.strip():
        params["where"] = where.strip()
    if full_time_only:
        params["full_time"] = 1

    try:
        payload = _request_adzuna_page(url, params)
    except (_NonRetryableAdzunaError, _RetryableAdzunaError) as exc:
        return [], 0, str(exc), None, assumptions

    raw_results = payload.get("results")
    if raw_results is None:
        raw_results = []
    if not isinstance(raw_results, list):
        return [], 0, "Adzuna returned malformed JSON ('results' is not a list).", None, assumptions

    try:
        total_count = int(payload.get("count") or 0)
    except (TypeError, ValueError):
        total_count = len(raw_results)

    if not raw_results:
        return (
            [],
            total_count,
            None,
            "Adzuna returned 0 postings for this query.",
            assumptions,
        )

    postings: list[Posting] = []
    predicted_count = 0
    for item in raw_results:
        if not isinstance(item, dict):
            continue
        posting = _normalize_adzuna_item(
            item,
            fallback_location=where or country_code.upper(),
            query_variant=what,
        )
        if posting is not None:
            if posting.salary_is_predicted:
                predicted_count += 1
            postings.append(posting)

    if predicted_count > 0:
        assumptions.append(
            f"Treated {predicted_count} Adzuna predicted salary figure(s) on page {safe_page} as not disclosed."
        )

    return postings, total_count, None, None, assumptions


class SearchJobsInput(BaseModel):
    """Typed tool arguments read by the LLM when calling ``search_jobs``."""

    what: str = Field(description="Job title or role keywords to search for (e.g. 'Data Analyst').")
    where: str = Field(
        default="",
        description="City, state, or region name within the target country (e.g. 'Bangalore').",
    )
    country: str = Field(
        description="2-letter Adzuna country code from LocationResolution (e.g. 'in', 'us', 'gb')."
    )
    max_days_old: int = Field(
        default=config.ADZUNA_DEFAULT_MAX_DAYS_OLD,
        ge=1,
        description="Only return postings published within this many days.",
    )
    page: int = Field(
        default=1,
        ge=1,
        description="1-based results page number to fetch from Adzuna.",
    )
    results_per_page: int = Field(
        default=config.ADZUNA_RESULTS_PER_PAGE,
        ge=1,
        le=config.ADZUNA_RESULTS_PER_PAGE,
        description="Number of postings per page (maximum 50).",
    )
    full_time_only: bool = Field(
        default=False,
        description="Set true to restrict results to full-time positions.",
    )


@tool("search_jobs", args_schema=SearchJobsInput)
def search_jobs(
    what: str,
    where: str,
    country: str,
    max_days_old: int = config.ADZUNA_DEFAULT_MAX_DAYS_OLD,
    page: int = 1,
    results_per_page: int = config.ADZUNA_RESULTS_PER_PAGE,
    full_time_only: bool = False,
) -> dict[str, Any]:
    """Search the Adzuna Jobs API for live job postings matching a role and location.

    Pass the 2-letter ``country`` code resolved by ``LocationResolution``; do not
    guess unsupported countries. Returns a compact JSON-serializable dict with
    keys ``postings``, ``total_count``, ``error``, query metadata, and optional
    ``note`` / ``assumptions``. Never raises exceptions.
    """
    get_usage_tracker().record_adzuna_call()
    fetched_at = datetime.now(timezone.utc).isoformat()
    postings, total_count, error, note, assumptions = _fetch_single_page(
        what=what,
        where=where,
        country=country,
        max_days_old=max_days_old,
        page=page,
        results_per_page=results_per_page,
        full_time_only=full_time_only,
    )
    result: dict[str, Any] = {
        "postings": [p.model_dump(mode="json") for p in postings],
        "total_count": total_count,
        "error": error,
        "query": what.strip(),
        "where": where.strip(),
        "country": country.strip().lower(),
        "max_days_old": int(max_days_old),
        "page": page,
        "fetched_at": fetched_at,
    }
    if note:
        result["note"] = note
    if assumptions:
        result["assumptions"] = assumptions
    return result


def _normalize_dedupe_text(value: str) -> str:
    """Collapse internal whitespace and casefold for deterministic comparison."""
    return " ".join(value.split()).casefold()


def dedupe_with_duplicates(postings: list[Posting]) -> tuple[list[Posting], list[Posting]]:
    """Separate unique postings from duplicates (by ID first, then title+company+location)."""
    seen_ids: set[str] = set()
    seen_composite_keys: set[tuple[str, str, str]] = set()
    unique: list[Posting] = []
    duplicates: list[Posting] = []

    for posting in postings:
        if posting.id in seen_ids:
            duplicates.append(posting)
            continue

        composite_key = (
            _normalize_dedupe_text(posting.title),
            _normalize_dedupe_text(posting.company),
            _normalize_dedupe_text(posting.location),
        )
        if composite_key in seen_composite_keys:
            duplicates.append(posting)
            continue

        seen_ids.add(posting.id)
        seen_composite_keys.add(composite_key)
        unique.append(posting)

    return unique, duplicates


def dedupe(postings: list[Posting]) -> tuple[list[Posting], int]:
    """Remove duplicate postings by ID first, then by (title, company, location)."""
    unique, duplicates = dedupe_with_duplicates(postings)
    return unique, len(duplicates)


def fetch_many_pages(
    what: str,
    where: str,
    country: str,
    target_postings: int = config.ADZUNA_DEFAULT_TARGET_POSTINGS,
    max_days_old: int = config.ADZUNA_DEFAULT_MAX_DAYS_OLD,
    full_time_only: bool = False,
    max_pages: int = config.ADZUNA_MAX_PAGES_PER_FETCH,
    results_per_page: int = config.ADZUNA_RESULTS_PER_PAGE,
) -> dict[str, Any]:
    """Paginate through Adzuna until target_postings is reached or pages run out."""
    collected: list[Posting] = []
    errors: list[str] = []
    assumptions: list[str] = []
    total_available = 0
    raw_count = 0

    safe_target = max(1, int(target_postings))
    safe_max_pages = max(1, int(max_pages))
    safe_rpp = max(1, min(int(results_per_page), config.ADZUNA_RESULTS_PER_PAGE))

    for page in range(1, safe_max_pages + 1):
        page_postings, page_total, error, _note, page_assumptions = _fetch_single_page(
            what=what,
            where=where,
            country=country,
            max_days_old=max_days_old,
            page=page,
            results_per_page=safe_rpp,
            full_time_only=full_time_only,
        )
        assumptions.extend(page_assumptions)

        if page == 1:
            total_available = page_total

        if error:
            errors.append(error)
            break

        if not page_postings:
            break

        raw_count += len(page_postings)
        collected.extend(page_postings)
        deduped, _ = dedupe(collected)

        if len(deduped) >= safe_target:
            break
        if total_available > 0 and page * safe_rpp >= total_available:
            break

    final_postings, duplicates_removed = dedupe(collected)
    return {
        "postings": final_postings,
        "raw_count": raw_count,
        "duplicates_removed": duplicates_removed,
        "total_available": total_available,
        "errors": errors,
        "assumptions": assumptions,
    }
