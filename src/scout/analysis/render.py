"""Markdown renderer and file exporter for validated Talent Market Briefs."""

from __future__ import annotations

from pathlib import Path

from scout import config
from scout.schemas import FIXED_SALARY_SELECTION_BIAS_NOTE, AnalysisSummary, MarketBrief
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
    """Render a deterministic Markdown brief solely from MarketBrief (single-source F9, Sec 14)."""
    resolved_summary = brief.metrics_summary or summary
    legacy_state = state or {}
    role = brief.role or legacy_state.get("role") or brief.recommendations.suggested_job_title
    location = brief.location or legacy_state.get("location") or "Target Market"
    intent = brief.original_user_intent or f"{role} in {location}"
    scope = brief.actual_retrieval_scope or f"{role} in {location}"

    lines: list[str] = [
        f"# Talent Market Brief: {role} ({location})",
        "",
        "## A. Executive Summary",
        brief.summary,
        "",
        f"- **Original User Intent:** {intent}",
        f"- **Actual Retrieval Scope:** {scope}",
    ]

    if resolved_summary is not None:
        unique_sampled = resolved_summary.total_fetched - resolved_summary.duplicates_removed
        if resolved_summary.market_total_openings is not None:
            hl_query = resolved_summary.market_headline_query or role
            hl_loc = resolved_summary.market_headline_location or location
            hl_days = resolved_summary.market_headline_date_range_days
            days_note = f", last {hl_days}d" if hl_days is not None else ""
            lines.append(
                f"- **API-Reported Search Count:** {resolved_summary.market_total_openings:,} "
                f"(query: `{hl_query}`, where: `{hl_loc}`{days_note}; {resolved_summary.market_headline_label})"
            )
        lines.append(
            f"- **Unique Sampled Postings:** {unique_sampled} "
            f"(raw fetched: {resolved_summary.total_fetched}, duplicates removed: {resolved_summary.duplicates_removed})"
        )
        lines.append(
            f"- **Relevant Analysed Postings:** {resolved_summary.relevant_postings} "
            f"(sent to extraction: {resolved_summary.pipeline_counts.sent_to_extraction if resolved_summary.pipeline_counts else resolved_summary.relevant_postings})"
        )
        lines.append(f"- **Overall Confidence:** {resolved_summary.confidence_level}")

    lines.extend(
        [
            "",
            "## B. Hiring Outlook",
            f"**{brief.hiring_outlook.rating}** ({brief.hiring_outlook.classification_label}) — {brief.hiring_outlook.reason}",
            f"- **Supporting Signal Keys:** {', '.join(brief.hiring_outlook.signals_used)}",
        ]
    )
    if resolved_summary is not None:
        emp_text = (
            f"relevant_postings={resolved_summary.relevant_postings}, "
            f"top_5_employers_share={resolved_summary.top_5_employers_share_pct}% ({resolved_summary.employer_market_structure}), "
            f"recent_7d_share={resolved_summary.posted_last_7_days_share_pct}%, "
            f"pay_disclosure_share={resolved_summary.salary_stats.disclosure_share_pct}%"
        )
        lines.append(f"- **Supporting Metrics:** {emp_text}")
    lines.extend(
        [
            f"- **Explicit Limitations:** {brief.hiring_outlook.limitations_note}",
            "",
            "## C. Key Market Insights",
            "| Insight | Confidence | Evidence n | Sample n | API Count | Evidence | Confidence Explanation |",
            "| --- | --- | ---: | ---: | ---: | --- | --- |",
        ]
    )

    default_sample_n = resolved_summary.relevant_postings if resolved_summary is not None else ""
    for ins in brief.insights:
        safe_stmt = ins.statement.replace("|", "/").strip()
        safe_ev = ins.evidence.replace("|", "/").strip()
        safe_rule = (ins.confidence_rule or "Deterministic calibration").replace("|", "/").strip()
        ev_n = ins.evidence_n if ins.evidence_n is not None else ins.supporting_postings
        samp_n = ins.sample_n if ins.sample_n is not None else default_sample_n
        api_n = f"{ins.api_reported_count:,}" if ins.api_reported_count is not None else "—"
        lines.append(
            f"| {safe_stmt} | {ins.confidence} | {ev_n} | {samp_n} | {api_n} | {safe_ev} | {safe_rule} |"
        )

    band = brief.recommendations.salary_band
    lines.extend(
        [
            "",
            "## D. Recommendations",
            f"- **Suggested Job Title:** {brief.recommendations.suggested_job_title}",
            f"- **Recommended Salary Range (Q1-Q3):** {_format_salary_band(brief)}",
            f"- **Salary Sample Size:** n = {band.sample_count}",
            f"- **Top Technical Skills (Confidence: {brief.recommendations.top_skills_confidence}):** {', '.join(brief.recommendations.top_skills)}",
            f"- **Skill Evidence Limitations:** {brief.recommendations.skill_evidence_note}",
        ]
    )
    if band.small_sample_caveat:
        lines.append(f"- **Salary Sample Caveat:** {band.small_sample_caveat}")
    if band.selection_bias_note:
        lines.append(f"- **Salary Selection-Bias Caveat:** {band.selection_bias_note}")

    lines.extend(["", "## E. Computed Market Metrics"])
    if resolved_summary is not None:
        unique_sampled = resolved_summary.total_fetched - resolved_summary.duplicates_removed
        hl_query = resolved_summary.market_headline_query or role
        hl_loc = resolved_summary.market_headline_location or location
        hl_val = (
            f"{resolved_summary.market_total_openings:,}"
            if resolved_summary.market_total_openings is not None
            else "N/A"
        )
        lines.extend(
            [
                "",
                "| Metric | Value | Definition |",
                "| --- | ---: | --- |",
                f"| Headline API count (`{hl_query}`, `{hl_loc}`) | {hl_val} | Indexed Adzuna matches returned for the initial primary query (not filtered, not summed across variants) |",
                f"| Unique deduplicated sample | {unique_sampled} | Unique postings retrieved across executed query variants ({resolved_summary.total_fetched} raw - {resolved_summary.duplicates_removed} duplicates) |",
                f"| Relevant analysed sample | {resolved_summary.relevant_postings} | Postings passing both pre-filter and extraction relevance checks ({resolved_summary.sampled_relevant_share_pct}% of deduplicated sample) |",
                "",
            ]
        )

        if resolved_summary.market_query_details:
            lines.extend(
                [
                    "### API Match Counts by Query Variant (Not Summed)",
                    "| Query | Location | Window (days) | Page | API Total Match Count | Returned | Retrieved At (UTC) |",
                    "| --- | --- | ---: | ---: | ---: | ---: | --- |",
                ]
            )
            for qd in resolved_summary.market_query_details:
                ts_str = qd.fetched_at.isoformat() if hasattr(qd.fetched_at, "isoformat") else (str(qd.fetched_at) if qd.fetched_at else "—")
                tot_str = f"{qd.total_count:,}" if qd.total_count is not None else "N/A"
                lines.append(
                    f"| {qd.query} | {qd.location} | {qd.date_range_days} | {qd.page} | {tot_str} | {qd.returned_count} | {ts_str} |"
                )
            lines.append("")
        elif resolved_summary.market_counts_by_query:
            per_query = ", ".join(
                f"{q}: {cnt}" for q, cnt in resolved_summary.market_counts_by_query.items()
            )
            lines.append(f"- **API Match Counts by Query Variant (not summed):** {per_query}")

        lines.append(
            f"- **Recency (relative to run timestamp):** {resolved_summary.posted_last_7_days_count} "
            f"({resolved_summary.posted_last_7_days_share_pct}%) in last 7 days; "
            f"{resolved_summary.posted_last_30_days_count} ({resolved_summary.posted_last_30_days_share_pct}%) in last 30 days; "
            f"median age: {resolved_summary.posting_age_median_days if resolved_summary.posting_age_median_days is not None else 'N/A'} days"
        )

        stats = resolved_summary.salary_stats
        if stats.sample_count > 0 and stats.median is not None:
            iqr_val = stats.iqr if stats.iqr is not None else (
                round(stats.p75 - stats.p25, 2) if (stats.p25 is not None and stats.p75 is not None) else 0.0
            )
            lines.append(
                f"- **Salary Statistics ({stats.currency}, {stats.period}, disclosed={stats.disclosed_count}, "
                f"plausible sample n={stats.sample_count}, disclosure={stats.disclosure_share_pct}%):** "
                f"Min {stats.min:,.0f} | P25 (Q1) {stats.p25:,.0f} | Median {stats.median:,.0f} | "
                f"P75 (Q3) {stats.p75:,.0f} | Max {stats.max:,.0f} | IQR {iqr_val:,.0f}"
            )
            if stats.currency_conversion_note:
                lines.append(f"- **Salary Normalisation & Currency Note:** {stats.currency_conversion_note}")
        else:
            lines.append(
                f"- **Salary Statistics ({stats.currency}, disclosure={stats.disclosure_share_pct}%):** "
                f"Not disclosed ({stats.note or 'No plausible non-predicted salary data'})"
            )

        if resolved_summary.top_skills:
            skills_text = ", ".join(
                f"{s.skill} ({s.count}/{resolved_summary.skills_sample_size}, {s.share_pct}%)"
                for s in resolved_summary.top_skills
            )
            lines.append(
                f"- **Snippet-based Technical Skill Frequencies (available Adzuna API descriptions, "
                f"n={resolved_summary.skills_sample_size}):** {skills_text}"
            )

        if resolved_summary.top_general_competencies:
            gen_text = ", ".join(
                f"{g.skill} ({g.count}/{resolved_summary.skills_sample_size}, {g.share_pct}%)"
                for g in resolved_summary.top_general_competencies
            )
            lines.append(
                f"- **General Competencies & Responsibilities (n={resolved_summary.skills_sample_size}):** {gen_text}"
            )

        if resolved_summary.avg_description_length > 0 or resolved_summary.max_description_length > 0:
            trunc_label = "truncated snippets" if resolved_summary.descriptions_truncated else "not clipped at API ceiling"
            lines.append(
                f"- **Snippet Quality:** avg {resolved_summary.avg_description_length} chars, "
                f"max {resolved_summary.max_description_length} chars, "
                f"truncated={resolved_summary.truncated_snippets_count}/{resolved_summary.relevant_postings} "
                f"({trunc_label}; snippet text only, no URL scraping)"
            )

        if resolved_summary.top_employers:
            emp_text = ", ".join(f"{e.employer} ({e.count})" for e in resolved_summary.top_employers)
            lines.append(
                f"- **Sample Employer Concentration (n={resolved_summary.employers_sample_size}, "
                f"structure={resolved_summary.employer_market_structure}):** "
                f"Top 5 hold {resolved_summary.top_5_employers_share_pct}% (#1 share {resolved_summary.top_employer_share_pct}%, "
                f"lead gap {resolved_summary.employer_leader_gap_pct}pp) — {emp_text}"
            )

    retry_count = brief.retry_count if brief.metrics_summary is not None else int(legacy_state.get("retry_count", 0))
    broadened = brief.broadened if brief.metrics_summary is not None else list(legacy_state.get("broadened") or [])
    fetch_errors = brief.fetch_errors if brief.metrics_summary is not None else list(legacy_state.get("fetch_errors") or [])
    dq = brief.data_quality

    lines.extend(["", "## F. Run Notes"])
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

    if dq is not None and dq.models_used:
        model_str = ", ".join(
            f"{m.model_name} [role={m.role}] ({m.calls} call(s), {m.total_tokens} tokens)"
            for m in dq.models_used
        )
        lines.append(f"- **Models Used:** {model_str}")

    if dq is not None:
        lines.append(f"- **Fallback Events:** {len(dq.fallback_events)}")
        for fb in dq.fallback_events:
            model_route = (
                f"{fb.primary_model} -> {fb.fallback_model}"
                if fb.primary_model or fb.fallback_model
                else "primary -> fallback"
            )
            lines.append(
                f"  - {fb.schema_or_node} ({model_route}): {fb.reason_code} ({fb.exception_type}, status={fb.status_code})"
            )

    if brief.run_notes.warnings:
        lines.append("- **Warnings:**")
        for warn in brief.run_notes.warnings:
            lines.append(f"  - {warn}")

    # Deterministic Data Quality & Limitations Section (Section G, F8)
    if dq is not None:
        lines.extend(["", "## Data Quality & Limitations"])
        if dq.run_timestamp is not None:
            lines.append(f"- **Run Timestamp (UTC):** {dq.run_timestamp.isoformat()}")
        lines.append(f"- **Overall Brief Confidence:** {dq.overall_confidence}")
        if dq.date_window_days is not None:
            lines.append(f"- **Search Date Window:** Last {dq.date_window_days} days")
        if brief.consistency_checks_passed is not None:
            lines.append(f"- **JSON / Evidence / Markdown Consistency Verified:** {brief.consistency_checks_passed}")

        if dq.pipeline_counts is not None:
            pc = dq.pipeline_counts
            stage1_sum = pc.duplicates_removed + pc.fetch_prefilter_irrelevant + pc.sent_to_extraction
            stage1_ok = stage1_sum == pc.raw_fetched
            stage2_sum = pc.extraction_failed + pc.extraction_irrelevant + pc.relevant_analysed
            stage2_ok = stage2_sum == pc.sent_to_extraction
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
                    f"| Stage 1 Fetch Reconciliation (`dups + prefilter_irr + sent`) | {stage1_sum} (ok={stage1_ok}) |",
                    f"| Stage 2 Extraction Reconciliation (`failed + ext_irr + rel`) | {stage2_sum} (ok={stage2_ok}) |",
                    f"| Full Pipeline Reconciliation sum | {pc.reconciled_sum} (reconciled_ok={pc.reconciled_ok}) |",
                    "",
                ]
            )

        lines.append(
            f"- **Market Total vs Sample:** API reported {dq.market_total_openings if dq.market_total_openings is not None else 'N/A'} "
            f"vs {dq.sampled_postings_count} unique sampled postings "
            f"({dq.sampled_relevant_share_pct}% relevant in sample). {dq.api_market_count_reproducibility_note}"
        )
        lines.append(
            f"- **Salary Sample Limitations:** Disclosed in {dq.salary_disclosed_count} postings ({dq.salary_disclosure_share_pct}%), "
            f"plausible sample n={dq.salary_sample_count}, predicted excluded={dq.salary_predicted_excluded_count}, "
            f"implausible dropped={dq.salary_implausible_excluded_count}. {FIXED_SALARY_SELECTION_BIAS_NOTE}"
        )
        lines.append(
            f"- **Skill Extraction Limitations:** {dq.skills_snippet_limitation} "
            f"(avg {dq.avg_description_length} chars, max {dq.max_description_length} chars, "
            f"truncated={dq.descriptions_truncated}, extraction_failed={dq.extraction_failed_count})."
        )
        lines.append(f"- **Adzuna Coverage Limitations:** {dq.adzuna_coverage_limitation}")
        lines.append(f"- **Demand-Side Outlook Limitations:** {dq.supply_data_limitation}")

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
