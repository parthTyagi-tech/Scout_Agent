"""Mock-only unit tests for Fix Plan 1 Sub-Phase 4.

Verifies:
- evidence.json row schema and A5 required fields (F7, A5)
- verify_brief.py independence: zero imports from scout/metrics (A5)
- Untouched brief.json + evidence.json passes verify_brief.py cleanly (F7, A5)
- Tampering with one number in brief.json causes verify_brief.py to fail loudly (A5)
- Single-source brief.json -> brief.md byte-for-byte determinism and DataQuality section (F8, F9)
"""

from __future__ import annotations

import ast
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

from scout import config
from scout.analysis.metrics import compute_analysis_summary
from scout.analysis.render import render_brief_markdown
from scout.nodes.write_brief import render_and_save_node, write_brief_node
from scout.schemas import (
    CurrencyDecision,
    FallbackEvent,
    HiringOutlook,
    Insight,
    MarketBrief,
    OutputAudit,
    Posting,
    PostingExtraction,
    QuestionAnswer,
    Recommendations,
    RunNotes,
    SalaryBand,
    SalaryDecision,
    SearchPlan,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import verify_brief  # noqa: E402


def test_verify_brief_has_no_scout_or_metrics_imports() -> None:
    """verify_brief.py must be stdlib-only and never import metrics.py or scout helpers (A5)."""
    source = (_REPO_ROOT / "verify_brief.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.append(node.module)
    assert all(not mod.startswith("scout") for mod in imported), f"Forbidden scout imports: {imported}"


def _build_full_sp4_state(tmp_path: Path) -> dict:
    run_ts = datetime(2026, 12, 11, 12, 0, tzinfo=timezone.utc)

    def _p(
        pid: str,
        *,
        days_ago: int = 2,
        company: str = "AcmeTech",
        s_min: float | None = 800000.0,
        s_max: float | None = 1200000.0,
        predicted: bool = False,
        title: str = "Data Analyst",
    ) -> Posting:
        return Posting(
            id=pid,
            title=title,
            company=company,
            location="Bangalore",
            salary_min=s_min,
            salary_max=s_max,
            salary_is_predicted=predicted,
            salary_currency="INR" if s_min is not None else None,
            created=run_ts - timedelta(days=days_ago),
            description="Analyse SQL, PostgreSQL, and Python datasets in Tableau dashboards.",
            url=f"https://www.adzuna.in/details/{pid}",
        )

    p_dup = _p("e1")
    p_pre_irr = _p("e-pre", title="Truck Driver", s_min=None, s_max=None)
    p_ext_irr = _p("e-ext", title="HR Lead", s_min=None, s_max=None)
    p_fail = _p("e-fail", s_min=None, s_max=None)
    rel_postings = [
        _p("e1", days_ago=1, company="Alpha", s_min=900000.0, s_max=1100000.0),
        _p("e2", days_ago=3, company="Alpha", s_min=500.0, s_max=700.0),         # hourly
        _p("e3", days_ago=10, company="Beta", s_min=1000000.0, s_max=1400000.0),
        _p("e4", days_ago=14, company="Gamma", s_min=700000.0, s_max=900000.0, predicted=True),  # predicted
        _p("e5", days_ago=20, company="Delta", s_min=1.0, s_max=2.0),            # implausible
        _p("e6", days_ago=25, company="Epsilon", s_min=None, s_max=None),
    ]
    deduped = [*rel_postings, p_pre_irr, p_ext_irr, p_fail]

    extractions = [
        PostingExtraction(
            posting_id=p.id,
            is_relevant=True,
            relevance_reason="Relevant Data Analyst opening.",
            technical_skills=["Postgres" if idx % 2 == 0 else "PostgreSQL", "Python"],
            general_competencies=["Stakeholder Management"],
            seniority_guess="mid",
        )
        for idx, p in enumerate(rel_postings)
    ] + [
        PostingExtraction(
            posting_id="e-ext",
            is_relevant=False,
            relevance_reason="HR role outside target scope.",
            technical_skills=[],
            general_competencies=[],
            seniority_guess="senior",
        )
    ]

    sal_decs = [
        SalaryDecision(posting_id="e1", detected_period="annual", is_plausible=True, reason="Annual INR"),
        SalaryDecision(posting_id="e2", detected_period="hourly", is_plausible=True, reason="Hourly INR"),
        SalaryDecision(posting_id="e3", detected_period="annual", is_plausible=True, reason="Annual INR"),
        SalaryDecision(posting_id="e5", detected_period="annual", is_plausible=False, reason="Placeholder value"),
    ]
    canon_map = {
        "Postgres": "PostgreSQL",
        "PostgreSQL": "PostgreSQL",
        "Python": "Python",
        "Stakeholder Management": "Stakeholder Management",
    }
    cat_map = {
        "PostgreSQL": "technical",
        "Python": "technical",
        "Stakeholder Management": "general",
    }

    summary = compute_analysis_summary(
        postings=deduped,
        extractions=extractions,
        salary_decisions=sal_decs,
        canonical_map=canon_map,
        target_currency="INR",
        total_fetched=len(deduped) + 1,  # 1 duplicate
        duplicates_removed=1,
        reference_time=run_ts,
        prefilter_irrelevant_ids=["e-pre"],
        market_counts_by_query={"Data Analyst": 412, "BI Analyst": 195},
        market_total_openings=412,
        category_map=cat_map,
    )

    plan = SearchPlan(
        title_variants=["Data Analyst", "BI Analyst"],
        location="Bangalore",
        country_code="in",
        date_range_days=30,
        target_postings=40,
    )
    return {
        "raw_request": "Data Analyst, Bangalore",
        "thread_id": "sp4-verify-run",
        "role": "Data Analyst",
        "location": "Bangalore",
        "run_timestamp": run_ts,
        "search_plan": plan,
        "plan_approved": True,
        "postings": deduped,
        "duplicate_postings": [p_dup],
        "raw_posting_count": len(deduped) + 1,
        "duplicates_removed": 1,
        "prefilter_irrelevant_ids": ["e-pre"],
        "prefilter_reasons": {"e-pre": "Non-analyst profession"},
        "batch_results": extractions,
        "salary_decisions": sal_decs,
        "skill_canonical_map": canon_map,
        "skill_category_map": cat_map,
        "excluded_role_skills": [],
        "market_counts_by_query": {"Data Analyst": 412, "BI Analyst": 195},
        "market_total_openings": 412,
        "analysis_summary": summary,
        "retry_count": 0,
        "broadened": [],
        "fetch_errors": [],
        "questions_asked_and_answers": [QuestionAnswer(question="Which city?", answer="Bangalore")],
        "fallback_events": [
            FallbackEvent(
                schema_or_node="BatchAnalysis",
                exception_type="RateLimitError",
                status_code=429,
                reason_code="rate_or_tpm_limit",
            )
        ],
    }


def test_evidence_verifier_single_source_and_tamper_detection(tmp_path: Path, monkeypatch) -> None:
    """verify_brief passes untouched outputs, catches tampered numbers, and guarantees single-source MD (F7-F9, A5)."""
    monkeypatch.setattr(config, "OUTPUTS_DIR", str(tmp_path))
    state = _build_full_sp4_state(tmp_path)
    summary = state["analysis_summary"]

    draft = MarketBrief(
        summary=(
            "Adzuna reports 412 open postings for Data Analyst in Bangalore across a sampled set of 6 relevant openings. "
            "PostgreSQL and Python lead technical skill demand."
        ),
        insights=[
            Insight(
                statement="Sample contains 6 relevant postings with 412 API-reported total openings.",
                confidence="Low",
                supporting_postings=6,
                evidence="relevant_postings = 6",
                metric_key="relevant_postings",
            ),
            Insight(
                statement=f"Median annual pay is INR {summary.salary_stats.median:,.0f} across {summary.salary_stats.sample_count} postings.",
                confidence="Low",
                supporting_postings=summary.salary_stats.sample_count,
                evidence=f"salary_stats.median = {summary.salary_stats.median}",
                metric_key="salary_stats.median",
            ),
        ],
        recommendations=Recommendations(
            suggested_job_title="Data Analyst",
            salary_band=SalaryBand(
                min=summary.salary_stats.p25,
                max=summary.salary_stats.p75,
                currency="INR",
                period="annual",
                sample_count=summary.salary_stats.sample_count,
            ),
            top_skills=["PostgreSQL", "Python"],
        ),
        hiring_outlook=HiringOutlook(
            rating="Hard to fill",
            reason="Only 6 relevant postings analysed across dispersed employers.",
            signals_used=["posting_volume", "pay_disclosure_share_pct"],
        ),
        run_notes=RunNotes(postings_analysed=6),
    )

    class _MockBriefLLM:
        def with_structured_output(self, schema):
            class _Bound:
                def invoke(self, _msgs):
                    if schema is OutputAudit:
                        return OutputAudit(passes=True)
                    return draft

            return _Bound()

    written = write_brief_node(state, llm_override=_MockBriefLLM())
    state["brief"] = written["brief"]
    state["warnings"] = written["warnings"]
    saved = render_and_save_node(state)

    brief_json_path = Path(saved["brief_paths"]["brief_json"])
    brief_md_path = Path(saved["brief_paths"]["brief_md"])
    evidence_json_path = Path(saved["brief_paths"]["evidence_json"])
    assert brief_json_path.is_file()
    assert brief_md_path.is_file()
    assert evidence_json_path.is_file()

    # 1. Check required A5 evidence.json columns exist on rows.
    ev_data = json.loads(evidence_json_path.read_text(encoding="utf-8"))
    assert len(ev_data["rows"]) == 10  # 1 dup + 1 prefilter + 1 ext_irr + 1 fail + 6 rel = 10 raw
    required_cols = {
        "id",
        "title",
        "company",
        "location",
        "created",
        "url",
        "status",
        "deciding_stage",
        "relevance_reason",
        "raw_skills",
        "canonical_skills",
        "technical_skills",
        "general_competencies",
        "skill_categories",
        "raw_salary",
        "salary_period_decided",
        "annual_normalised_salary",
        "inclusion_or_exclusion_reason",
        "run_timestamp",
    }
    for row in ev_data["rows"]:
        assert required_cols.issubset(set(row.keys()))

    # 2. Untouched brief.json passes independent verify_brief.py cleanly.
    ok, mismatches = verify_brief.verify_brief_files(brief_json_path, evidence_json_path)
    assert ok is True, f"Expected verification pass, got mismatches: {mismatches}"
    assert mismatches == []

    # 3. Single-source F9: re-rendering from brief.json produces identical brief.md; Data Quality section exists.
    brief_json_text = brief_json_path.read_text(encoding="utf-8")
    md_text = brief_md_path.read_text(encoding="utf-8")
    assert render_brief_markdown(MarketBrief.model_validate_json(brief_json_text)) == md_text
    assert "## Data Quality & Limitations" in md_text
    assert "412" in md_text
    assert "BI Analyst: 195" in md_text
    assert "rate_or_tpm_limit" in md_text
    assert f"{summary.salary_stats.p25:,.0f}" in md_text
    assert f"{summary.salary_stats.p75:,.0f}" in md_text

    # 4. Tampering with ONE number in brief.json causes verify_brief.py to fail loudly (A5).
    tampered = json.loads(brief_json_text)
    tampered["metrics_summary"]["relevant_postings"] = 99
    tampered_path = tmp_path / "tampered_brief.json"
    tampered_path.write_text(json.dumps(tampered, indent=2), encoding="utf-8")

    ok_tampered, err_tampered = verify_brief.verify_brief_files(tampered_path, evidence_json_path)
    assert ok_tampered is False
    assert any("relevant_postings" in msg for msg in err_tampered)
