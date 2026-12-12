"""Evidence table generator producing per-posting traceability JSON (F7, A5).

Writes ``evidence.json`` with one row per fetched posting carrying its terminal
status, deciding stage, relevance rationale, raw and canonicalised skills,
skill categories, raw salary, decided period, normalised annual pay (or null),
inclusion/exclusion reason, and fixed ``run_timestamp``.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from scout.analysis.metrics import annualize_salary
from scout.schemas import (
    AnalysisSummary,
    DecidingStage,
    Posting,
    PostingExtraction,
    SalaryDecision,
    TerminalStatus,
)


def _compute_posting_salary_row(
    posting: Posting,
    decision: SalaryDecision | None,
) -> tuple[dict[str, Any], str, float | None, str | None, str | None]:
    """Return raw salary dict, period decided, annualised midpoint (or null), formula, and salary note."""
    from scout import config

    raw_salary = {
        "min": posting.salary_min,
        "max": posting.salary_max,
        "currency": posting.salary_currency,
        "is_predicted": posting.salary_is_predicted,
    }
    if posting.salary_is_predicted:
        return (
            raw_salary,
            "not_disclosed",
            None,
            None,
            "Adzuna predicted salary excluded as undisclosed",
        )
    if posting.salary_min is None and posting.salary_max is None:
        return raw_salary, "not_disclosed", None, None, None

    if decision is None:
        return raw_salary, "unknown", None, None, "Missing salary normalisation decision"
    if not decision.is_plausible or decision.detected_period == "unknown":
        return (
            raw_salary,
            decision.detected_period,
            None,
            None,
            f"Excluded from salary stats ({decision.reason})",
        )

    if posting.salary_min is not None and posting.salary_max is not None:
        midpoint = (posting.salary_min + posting.salary_max) / 2.0
    elif posting.salary_min is not None:
        midpoint = posting.salary_min
    else:
        midpoint = float(posting.salary_max or 0.0)

    multipliers = {
        "annual": "1",
        "monthly": str(config.MONTHS_PER_YEAR),
        "weekly": str(config.WORK_WEEKS_PER_YEAR),
        "daily": str(config.WORK_DAYS_PER_YEAR),
        "hourly": str(config.WORK_HOURS_PER_YEAR),
    }
    annual = annualize_salary(midpoint, decision.detected_period)
    if annual is None or annual <= 0.0:
        return (
            raw_salary,
            decision.detected_period,
            None,
            None,
            "Non-positive or unconvertible annual salary",
        )

    factor_str = multipliers.get(decision.detected_period, "1")
    formula = f"annual = midpoint({midpoint:,.2f}) * {factor_str} [{decision.detected_period}]"
    return raw_salary, decision.detected_period, round(annual, 2), formula, None


def build_evidence_payload(
    *,
    state: dict[str, Any],
    summary: AnalysisSummary,
) -> dict[str, Any]:
    """Construct complete per-posting traceability JSON matching AnalysisSummary."""
    run_ts = summary.run_timestamp or state.get("run_timestamp") or datetime.now(timezone.utc)
    if isinstance(run_ts, datetime) and run_ts.tzinfo is None:
        run_ts = run_ts.replace(tzinfo=timezone.utc)
    run_ts_iso = run_ts.isoformat() if isinstance(run_ts, datetime) else str(run_ts)

    postings: list[Posting] = list(state.get("postings") or [])
    duplicate_postings: list[Posting] = list(state.get("duplicate_postings") or [])
    prefilter_irr = set(state.get("prefilter_irrelevant_ids") or [])
    prefilter_reasons: dict[str, str] = dict(state.get("prefilter_reasons") or {})
    extractions_by_id: dict[str, PostingExtraction] = {
        ext.posting_id: ext for ext in (state.get("batch_results") or [])
    }
    salary_dec_by_id: dict[str, SalaryDecision] = {
        dec.posting_id: dec for dec in (state.get("salary_decisions") or [])
    }
    canonical_map: dict[str, str] = dict(state.get("skill_canonical_map") or {})
    category_map: dict[str, str] = dict(state.get("skill_category_map") or {})
    excluded_skills: list[str] = list(state.get("excluded_role_skills") or [])
    excluded_cf = {s.strip().casefold() for s in excluded_skills if s.strip()}

    rows: list[dict[str, Any]] = []

    def _serialize_row(
        p: Posting,
        *,
        status: TerminalStatus,
        deciding_stage: DecidingStage,
        relevance_reason: str,
        raw_skills: list[str],
        canonical_skills: list[str],
        technical_skills: list[str],
        general_competencies: list[str],
        skill_categories: dict[str, str],
        raw_salary: dict[str, Any],
        salary_period_decided: str,
        annual_normalised_salary: float | None,
        normalization_formula: str | None,
        seniority_guess: str,
        inclusion_or_exclusion_reason: str,
    ) -> dict[str, Any]:
        from scout import config

        created_dt = p.created
        if isinstance(created_dt, datetime) and created_dt.tzinfo is None:
            created_dt = created_dt.replace(tzinfo=timezone.utc)
        created_iso = created_dt.isoformat() if isinstance(created_dt, datetime) else str(created_dt)
        desc_text = (p.description or "").strip()
        desc_len = len(desc_text)
        is_trunc = (
            config.ADZUNA_SNIPPET_CEILING_LOW_CHARS
            <= desc_len
            <= config.ADZUNA_SNIPPET_TRUNCATION_WARN_CHARS
        )
        return {
            "id": p.id,
            "title": p.title,
            "company": p.company,
            "location": p.location,
            "created": created_iso,
            "url": p.url,
            "query_variant": p.query_variant or "",
            "description_length": desc_len,
            "is_truncated": is_trunc,
            "raw_snippet": desc_text,
            "status": status,
            "deciding_stage": deciding_stage,
            "seniority_guess": seniority_guess,
            "relevance_reason": relevance_reason,
            "raw_skills": raw_skills,
            "canonical_skills": canonical_skills,
            "technical_skills": technical_skills,
            "general_competencies": general_competencies,
            "skill_categories": skill_categories,
            "raw_salary": raw_salary,
            "salary_period_decided": salary_period_decided,
            "annual_normalised_salary": annual_normalised_salary,
            "normalization_formula": normalization_formula,
            "inclusion_or_exclusion_reason": inclusion_or_exclusion_reason,
            "run_timestamp": run_ts_iso,
        }

    # First emit duplicate rows so raw_fetched matches total rows cleanly when tracked.
    for dup in duplicate_postings:
        rows.append(
            _serialize_row(
                dup,
                status="duplicate",
                deciding_stage="fetch_prefilter",
                relevance_reason="Dropped before analysis as duplicate posting (ID or title+company+location).",
                raw_skills=[],
                canonical_skills=[],
                technical_skills=[],
                general_competencies=[],
                skill_categories={},
                raw_salary={
                    "min": dup.salary_min,
                    "max": dup.salary_max,
                    "currency": dup.salary_currency,
                    "is_predicted": dup.salary_is_predicted,
                },
                salary_period_decided="not_evaluated",
                annual_normalised_salary=None,
                normalization_formula=None,
                seniority_guess="unspecified",
                inclusion_or_exclusion_reason="Excluded: duplicate posting removed in fetch_prefilter.",
            )
        )

    for p in postings:
        raw_sal, period_dec, annual_val, norm_formula, sal_note = _compute_posting_salary_row(
            p,
            salary_dec_by_id.get(p.id),
        )
        if p.id in prefilter_irr:
            reason = prefilter_reasons.get(p.id) or "Judged irrelevant during fetch pre-filter."
            rows.append(
                _serialize_row(
                    p,
                    status="judged_irrelevant",
                    deciding_stage="fetch_prefilter",
                    relevance_reason=reason,
                    raw_skills=[],
                    canonical_skills=[],
                    technical_skills=[],
                    general_competencies=[],
                    skill_categories={},
                    raw_salary=raw_sal,
                    salary_period_decided="not_evaluated",
                    annual_normalised_salary=None,
                    normalization_formula=None,
                    seniority_guess="unspecified",
                    inclusion_or_exclusion_reason=f"Excluded in fetch_prefilter: {reason}",
                )
            )
            continue

        ext = extractions_by_id.get(p.id)
        if ext is None:
            rows.append(
                _serialize_row(
                    p,
                    status="extraction_failed",
                    deciding_stage="extraction",
                    relevance_reason="No PostingExtraction returned after smaller-chunk and fallback retries.",
                    raw_skills=[],
                    canonical_skills=[],
                    technical_skills=[],
                    general_competencies=[],
                    skill_categories={},
                    raw_salary=raw_sal,
                    salary_period_decided="not_evaluated",
                    annual_normalised_salary=None,
                    normalization_formula=None,
                    seniority_guess="unspecified",
                    inclusion_or_exclusion_reason="Excluded: extraction failed after retries.",
                )
            )
            continue

        # Build deduplicated canonical skills and categories matching compute_analysis_summary.
        raw_tech = [s.strip() for s in (ext.technical_skills or []) if s.strip()]
        raw_gen = [s.strip() for s in (ext.general_competencies or []) if s.strip()]
        if not raw_tech and not raw_gen:
            raw_tech = [s.strip() for s in (ext.normalized_skills or []) if s.strip()]
        raw_all: list[str] = []
        for s in [*raw_tech, *raw_gen]:
            if s not in raw_all:
                raw_all.append(s)

        per_posting_cat: dict[str, str] = {}
        for raw_list, default_cat in [(raw_tech, "technical"), (raw_gen, "general")]:
            for raw_s in raw_list:
                if raw_s.casefold() in excluded_cf:
                    continue
                canonical = canonical_map.get(raw_s, raw_s).strip()
                if not canonical or canonical.casefold() in excluded_cf:
                    continue
                resolved_cat = "general" if category_map.get(canonical, default_cat) == "general" else "technical"
                if canonical not in per_posting_cat or resolved_cat == "technical":
                    per_posting_cat[canonical] = resolved_cat

        canonical_list = list(per_posting_cat.keys())
        tech_canon = [c for c, cat in per_posting_cat.items() if cat == "technical"]
        gen_canon = [c for c, cat in per_posting_cat.items() if cat == "general"]

        if not ext.is_relevant:
            rows.append(
                _serialize_row(
                    p,
                    status="judged_irrelevant",
                    deciding_stage="extraction",
                    relevance_reason=ext.relevance_reason,
                    raw_skills=raw_all,
                    canonical_skills=canonical_list,
                    technical_skills=tech_canon,
                    general_competencies=gen_canon,
                    skill_categories=per_posting_cat,
                    raw_salary=raw_sal,
                    salary_period_decided="not_evaluated",
                    annual_normalised_salary=None,
                    normalization_formula=None,
                    seniority_guess=ext.seniority_guess,
                    inclusion_or_exclusion_reason=f"Excluded at extraction: {ext.relevance_reason}",
                )
            )
            continue

        incl_reason = "Included in relevant_analysed sample"
        if annual_val is not None:
            incl_reason += f" & compensation stats (annualized {summary.salary_stats.currency} {annual_val:,.2f})."
        elif sal_note:
            incl_reason += f"; compensation omitted ({sal_note})."
        else:
            incl_reason += "; compensation undisclosed."

        rows.append(
            _serialize_row(
                p,
                status="relevant_analysed",
                deciding_stage="extraction",
                relevance_reason=ext.relevance_reason,
                raw_skills=raw_all,
                canonical_skills=canonical_list,
                technical_skills=tech_canon,
                general_competencies=gen_canon,
                skill_categories=per_posting_cat,
                raw_salary=raw_sal,
                salary_period_decided=period_dec,
                annual_normalised_salary=annual_val,
                normalization_formula=norm_formula,
                seniority_guess=ext.seniority_guess,
                inclusion_or_exclusion_reason=incl_reason,
            )
        )

    plan = state.get("search_plan")
    search_days = getattr(plan, "date_range_days", None)
    return {
        "schema_version": "1.1",
        "run_timestamp": run_ts_iso,
        "thread_id": str(state.get("thread_id") or "default_thread"),
        "role": str(state.get("original_role") or state.get("role") or state.get("raw_request") or ""),
        "location": str(state.get("original_location") or state.get("location") or ""),
        "search_date_range_days": search_days,
        "market_counts_by_query": dict(summary.market_counts_by_query),
        "market_total_openings": summary.market_total_openings,
        "market_headline_query": summary.market_headline_query,
        "market_headline_location": summary.market_headline_location,
        "market_headline_date_range_days": summary.market_headline_date_range_days,
        "market_query_details": [m.model_dump(mode="json") for m in summary.market_query_details],
        "pipeline_counts": (
            summary.pipeline_counts.model_dump(mode="json")
            if summary.pipeline_counts is not None
            else None
        ),
        "canonical_skill_map": canonical_map,
        "skill_category_map": category_map,
        "excluded_role_skills": excluded_skills,
        "rows": rows,
    }


def save_evidence_json(
    thread_id: str,
    evidence_payload: dict[str, Any],
    *,
    base_dir: str | Path | None = None,
) -> Path:
    """Write evidence.json alongside brief.json and brief.md under outputs/<thread_id>/."""
    from scout import config

    safe_thread = "".join(ch if (ch.isalnum() or ch in ("-", "_")) else "_" for ch in thread_id.strip())
    if not safe_thread:
        safe_thread = "default_thread"

    root = Path(base_dir) if base_dir is not None else Path(config.OUTPUTS_DIR)
    out_dir = root / safe_thread
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "evidence.json"
    out_path.write_text(json.dumps(evidence_payload, indent=2), encoding="utf-8")
    return out_path
