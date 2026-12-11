"""Markdown renderer and file exporter for validated Talent Market Briefs."""

from __future__ import annotations

from pathlib import Path

from scout import config
from scout.schemas import AnalysisSummary, MarketBrief
from scout.state import AgentState


def _format_salary_band(brief: MarketBrief) -> str:
    """Format recommended Q1-Q3 salary band with sample size n and caveats cleanly."""
    band = brief.recommendations.salary_band
    if band.min is None or band.max is None:
        note = band.note or "Not disclosed in fetched postings"
        return f"Not disclosed (n=0; {note})"
    base = f"{band.currency} {band.min:,.0f} - {band.max:,.0f} ({band.period}, Q1-Q3 IQR, n={band.sample_count})"
    if band.context_min is not None and band.context_max is not None:
        base += f" [full range context: {band.currency} {band.context_min:,.0f} - {band.context_max:,.0f}]"
    return base


def render_brief_markdown(
    brief: MarketBrief,
    summary: AnalysisSummary | None = None,
    state: AgentState | None = None,
) -> str:
    """Render a deterministic Markdown brief solely from MarketBrief (single-source F9)."""
    resolved_summary = brief.metrics_summary or summary
    legacy_state = state or {}
    role = brief.role or legacy_state.get("role") or brief.recommendations.suggested_job_title
    location = brief.location or legacy_state.get("location") or "Target Market"

    lines: list[str] = [
        f"# Talent Market Brief: {role} ({location})",
        "",
        "## Executive Summary",
        brief.summary,
        "",
        "## Hiring Outlook",
        f"**{brief.hiring_outlook.rating}** — {brief.hiring_outlook.reason}",
        f"- **Signals Used:** {', '.join(brief.hiring_outlook.signals_used)}",
        f"- **Outlook Limitation:** {brief.hiring_outlook.limitations_note}",
        "",
        "## Key Market Insights",
        "| Insight | Confidence | Supporting Postings (n) | Evidence | Confidence Rule |",
        "| --- | --- | ---: | --- | --- |",
    ]

    for ins in brief.insights:
        safe_stmt = ins.statement.replace("|", "/").strip()
        safe_ev = ins.evidence.replace("|", "/").strip()
        safe_rule = (ins.confidence_rule or "Deterministic calibration").replace("|", "/").strip()
        lines.append(
            f"| {safe_stmt} | {ins.confidence} | {ins.supporting_postings} | {safe_ev} | {safe_rule} |"
        )

    lines.extend(
        [
            "",
            "## Recommendations",
            f"- **Suggested Job Title:** {brief.recommendations.suggested_job_title}",
            f"- **Recommended Salary Band (Q1-Q3):** {_format_salary_band(brief)}",
            f"- **Top Technical Skills to Lead With (Confidence: {brief.recommendations.top_skills_confidence}):** {', '.join(brief.recommendations.top_skills)}",
            f"- **Skill Evidence Scope:** {brief.recommendations.skill_evidence_note}",
            "",
            "## Computed Market Metrics",
        ]
    )

    if resolved_summary is not None:
        if resolved_summary.market_total_openings is not None:
            lines.append(
                f"- **API-Reported Market Openings:** {resolved_summary.market_total_openings} "
                f"({resolved_summary.market_headline_label})"
            )
        if resolved_summary.market_counts_by_query:
            per_query = ", ".join(
                f"{q}: {cnt}" for q, cnt in resolved_summary.market_counts_by_query.items()
            )
            lines.append(f"- **API Match Counts by Query Variant (not summed):** {per_query}")
        lines.append(
            f"- **Sample Analysed (n):** {resolved_summary.relevant_postings} relevant posting(s) "
            f"(Raw fetched: {resolved_summary.total_fetched}, Duplicates removed: {resolved_summary.duplicates_removed}, "
            f"Filtered irrelevant: {resolved_summary.irrelevant_postings}, Sample relevance share: {resolved_summary.sampled_relevant_share_pct}%)"
        )
        lines.append(f"- **Overall Evidence Confidence:** {resolved_summary.confidence_level}")
        lines.append(
            f"- **Sample Recency:** {resolved_summary.posted_last_7_days_count} ({resolved_summary.posted_last_7_days_share_pct}%) in last 7 days; "
            f"{resolved_summary.posted_last_30_days_count} ({resolved_summary.posted_last_30_days_share_pct}%) in last 30 days; "
            f"median age: {resolved_summary.posting_age_median_days if resolved_summary.posting_age_median_days is not None else 'N/A'} days"
        )

        stats = resolved_summary.salary_stats
        if stats.sample_count > 0 and stats.median is not None:
            lines.append(
                f"- **Sample Compensation ({stats.currency}, {stats.period}, n={stats.sample_count}, disclosure={stats.disclosure_share_pct}%):** "
                f"P25 (Q1) {stats.p25:,.0f} | Median {stats.median:,.0f} | P75 (Q3) {stats.p75:,.0f} "
                f"(Min {stats.min:,.0f} - Max {stats.max:,.0f} context)"
            )
        else:
            lines.append(
                f"- **Sample Compensation ({stats.currency}, disclosure={stats.disclosure_share_pct}%):** "
                f"Not disclosed ({stats.note or 'No plausible non-predicted salary data'})"
            )
        if brief.recommendations.salary_band.small_sample_caveat:
            lines.append(f"- **Compensation Sample Caveat:** {brief.recommendations.salary_band.small_sample_caveat}")
        if brief.recommendations.salary_band.selection_bias_note:
            lines.append(f"- **Compensation Bias Caveat:** {brief.recommendations.salary_band.selection_bias_note}")

        if resolved_summary.top_skills:
            skills_text = ", ".join(
                f"{s.skill} ({s.count}, {s.share_pct}%)" for s in resolved_summary.top_skills
            )
            lines.append(f"- **Top Technical Skills (n={resolved_summary.skills_sample_size}):** {skills_text}")

        if resolved_summary.top_general_competencies:
            gen_text = ", ".join(
                f"{g.skill} ({g.count}, {g.share_pct}%)"
                for g in resolved_summary.top_general_competencies
            )
            lines.append(
                f"- **General Competencies & Responsibilities (n={resolved_summary.skills_sample_size}):** {gen_text}"
            )

        if resolved_summary.avg_description_length > 0 or resolved_summary.max_description_length > 0:
            trunc_label = "truncated snippets" if resolved_summary.descriptions_truncated else "not clipped at API ceiling"
            lines.append(
                f"- **Description Snippet Length:** avg {resolved_summary.avg_description_length} chars, "
                f"max {resolved_summary.max_description_length} chars ({trunc_label}; snippet text only, no URL scraping)"
            )

        if resolved_summary.top_employers:
            emp_text = ", ".join(f"{e.employer} ({e.count})" for e in resolved_summary.top_employers)
            lines.append(
                f"- **Sample Employer Concentration (n={resolved_summary.employers_sample_size}, structure={resolved_summary.employer_market_structure}):** "
                f"Top 5 hold {resolved_summary.top_5_employers_share_pct}% (#1 share {resolved_summary.top_employer_share_pct}%, "
                f"lead gap {resolved_summary.employer_leader_gap_pct}pp) — {emp_text}"
            )

    retry_count = brief.retry_count if brief.metrics_summary is not None else int(legacy_state.get("retry_count", 0))
    broadened = brief.broadened if brief.metrics_summary is not None else list(legacy_state.get("broadened") or [])
    fetch_errors = brief.fetch_errors if brief.metrics_summary is not None else list(legacy_state.get("fetch_errors") or [])

    lines.extend(["", "## Run Notes"])
    if resolved_summary is not None:
        lines.append(
            f"- **Postings Analysed:** {brief.run_notes.postings_analysed} relevant "
            f"(raw: {resolved_summary.total_fetched}, deduplicated: {resolved_summary.total_fetched - resolved_summary.duplicates_removed})"
        )
    else:
        lines.append(f"- **Postings Analysed:** {brief.run_notes.postings_analysed} relevant")
    lines.append(f"- **Broadening Retries Used:** {retry_count}")

    if broadened:
        lines.append("- **Broadening Steps Applied:**")
        for step in broadened:
            lines.append(f"  - {step}")

    if brief.run_notes.questions_and_answers:
        lines.append("- **Clarifying Questions & Answers:**")
        for qa in brief.run_notes.questions_and_answers:
            lines.append(f"  - **Q:** {qa.question} **A:** {qa.answer}")
    else:
        lines.append("- **Clarifying Questions & Answers:** None (request was clear)")

    if fetch_errors:
        lines.append("- **Tool / Fetch Errors:**")
        for err in fetch_errors:
            lines.append(f"  - {err}")

    if brief.run_notes.assumptions:
        lines.append("- **Assumptions:**")
        for item in brief.run_notes.assumptions:
            lines.append(f"  - {item}")

    if brief.run_notes.warnings:
        lines.append("- **Warnings:**")
        for warn in brief.run_notes.warnings:
            lines.append(f"  - {warn}")

    # Deterministic Data Quality & Limitations Section (F8)
    dq = brief.data_quality
    if dq is not None:
        lines.extend(["", "## Data Quality & Limitations"])
        if dq.run_timestamp is not None:
            lines.append(f"- **Run Timestamp (UTC):** {dq.run_timestamp.isoformat()}")
        lines.append(f"- **Overall Brief Confidence:** {dq.overall_confidence}")
        if dq.date_window_days is not None:
            lines.append(f"- **Search Date Window:** Last {dq.date_window_days} days")

        if dq.pipeline_counts is not None:
            pc = dq.pipeline_counts
            lines.extend(
                [
                    "",
                    "| Pipeline Stage / Status | Count |",
                    "| --- | ---: |",
                    f"| Raw fetched | {pc.raw_fetched} |",
                    f"| Duplicates removed (fetch_prefilter) | {pc.duplicates_removed} |",
                    f"| Judged irrelevant (fetch_prefilter) | {pc.fetch_prefilter_irrelevant} |",
                    f"| Sent to extraction | {pc.sent_to_extraction} |",
                    f"| Extraction failed | {pc.extraction_failed} |",
                    f"| Judged irrelevant (extraction) | {pc.extraction_irrelevant} |",
                    f"| Relevant analysed | {pc.relevant_analysed} |",
                    f"| Reconciliation sum | {pc.reconciled_sum} (reconciled_ok={pc.reconciled_ok}) |",
                    "",
                ]
            )

        lines.append(
            f"- **Market Total vs Sample:** API reported {dq.market_total_openings if dq.market_total_openings is not None else 'N/A'} "
            f"vs {dq.sampled_postings_count} unique sampled postings "
            f"({dq.sampled_relevant_share_pct}% relevant in sample). {dq.api_market_count_reproducibility_note}"
        )
        lines.append(
            f"- **Salary Data Quality:** Disclosed in {dq.salary_disclosed_count} postings ({dq.salary_disclosure_share_pct}%), "
            f"plausible sample n={dq.salary_sample_count}, predicted excluded={dq.salary_predicted_excluded_count}, "
            f"implausible dropped={dq.salary_implausible_excluded_count}."
        )
        lines.append(
            f"- **Description Snippet Quality:** avg {dq.avg_description_length} chars, "
            f"max {dq.max_description_length} chars, truncated={dq.descriptions_truncated}, "
            f"extraction_failed={dq.extraction_failed_count}."
        )
        if dq.models_used:
            model_str = ", ".join(
                f"{m.model_name} [role={m.role}] ({m.calls} call(s), {m.total_tokens} tokens)"
                for m in dq.models_used
            )
            lines.append(f"- **LLM Models Used:** {model_str}")
        lines.append(f"- **Fallback Triggers:** {len(dq.fallback_events)}")
        for fb in dq.fallback_events:
            lines.append(
                f"  - {fb.schema_or_node}: {fb.reason_code} ({fb.exception_type}, status={fb.status_code})"
            )
        lines.append(f"- **Supply & Time-to-Hire Scope:** {dq.supply_data_limitation}")
        lines.append(f"- **Adzuna Coverage Scope:** {dq.adzuna_coverage_limitation}")
        lines.append(f"- **Skills Extraction Scope:** {dq.skills_snippet_limitation}")

    return "\n".join(lines) + "\n"


def save_brief_outputs(
    thread_id: str,
    brief: MarketBrief,
    brief_markdown: str,
    *,
    base_dir: str | Path | None = None,
) -> dict[str, str]:
    """Save brief.json and brief.md under outputs/<thread_id>/ and return paths."""
    safe_thread = "".join(ch if (ch.isalnum() or ch in ("-", "_")) else "_" for ch in thread_id.strip())
    if not safe_thread:
        safe_thread = "default_thread"

    root = Path(base_dir) if base_dir is not None else Path(config.OUTPUTS_DIR)
    out_dir = root / safe_thread
    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / "brief.json"
    md_path = out_dir / "brief.md"

    json_path.write_text(brief.model_dump_json(indent=2), encoding="utf-8")
    md_path.write_text(brief_markdown, encoding="utf-8")

    return {
        "brief_json": str(json_path),
        "brief_md": str(md_path),
    }
