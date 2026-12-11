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
    summary: AnalysisSummary,
    state: AgentState,
) -> str:
    """Render a deterministic, client-ready Markdown brief from MarketBrief and AnalysisSummary."""
    role = state.get("role") or brief.recommendations.suggested_job_title
    location = state.get("location") or "Target Market"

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
        "| Insight | Confidence | Supporting Postings (n) | Evidence |",
        "| --- | --- | ---: | --- |",
    ]

    for ins in brief.insights:
        safe_stmt = ins.statement.replace("|", "/").strip()
        safe_ev = ins.evidence.replace("|", "/").strip()
        lines.append(
            f"| {safe_stmt} | {ins.confidence} | {ins.supporting_postings} | {safe_ev} |"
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
            f"- **Relevant Postings:** {summary.relevant_postings} (Raw fetched: {summary.total_fetched}, Duplicates removed: {summary.duplicates_removed}, Filtered irrelevant: {summary.irrelevant_postings})",
            f"- **Overall Evidence Confidence:** {summary.confidence_level}",
            f"- **Recency:** {summary.posted_last_7_days_count} ({summary.posted_last_7_days_share_pct}%) in last 7 days; {summary.posted_last_30_days_count} ({summary.posted_last_30_days_share_pct}%) in last 30 days; median age: {summary.posting_age_median_days if summary.posting_age_median_days is not None else 'N/A'} days",
        ]
    )

    stats = summary.salary_stats
    if stats.sample_count > 0 and stats.median is not None:
        lines.append(
            f"- **Compensation ({stats.currency}, {stats.period}, n={stats.sample_count}, disclosure={stats.disclosure_share_pct}%):** "
            f"P25 (Q1) {stats.p25:,.0f} | Median {stats.median:,.0f} | P75 (Q3) {stats.p75:,.0f} "
            f"(Min {stats.min:,.0f} - Max {stats.max:,.0f} context)"
        )
    else:
        lines.append(
            f"- **Compensation ({stats.currency}, disclosure={stats.disclosure_share_pct}%):** "
            f"Not disclosed ({stats.note or 'No plausible non-predicted salary data'})"
        )
    if brief.recommendations.salary_band.small_sample_caveat:
        lines.append(f"- **Compensation Sample Caveat:** {brief.recommendations.salary_band.small_sample_caveat}")
    if brief.recommendations.salary_band.selection_bias_note:
        lines.append(f"- **Compensation Bias Caveat:** {brief.recommendations.salary_band.selection_bias_note}")

    if summary.top_skills:
        skills_text = ", ".join(
            f"{s.skill} ({s.count}, {s.share_pct}%)" for s in summary.top_skills
        )
        lines.append(f"- **Top Technical Skills (n={summary.skills_sample_size}):** {skills_text}")

    if summary.top_general_competencies:
        gen_text = ", ".join(
            f"{g.skill} ({g.count}, {g.share_pct}%)" for g in summary.top_general_competencies
        )
        lines.append(f"- **General Competencies & Responsibilities (n={summary.skills_sample_size}):** {gen_text}")

    if summary.avg_description_length > 0 or summary.max_description_length > 0:
        trunc_label = "truncated snippets" if summary.descriptions_truncated else "not clipped at API ceiling"
        lines.append(
            f"- **Description Snippet Length:** avg {summary.avg_description_length} chars, "
            f"max {summary.max_description_length} chars ({trunc_label}; snippet text only, no URL scraping)"
        )

    if summary.top_employers:
        emp_text = ", ".join(f"{e.employer} ({e.count})" for e in summary.top_employers)
        lines.append(
            f"- **Employer Concentration (n={summary.employers_sample_size}, structure={summary.employer_market_structure}):** "
            f"Top 5 hold {summary.top_5_employers_share_pct}% (#1 share {summary.top_employer_share_pct}%, "
            f"lead gap {summary.employer_leader_gap_pct}pp) — {emp_text}"
        )

    lines.extend(["", "## Run Notes"])
    lines.append(
        f"- **Postings Analysed:** {brief.run_notes.postings_analysed} relevant "
        f"(raw: {summary.total_fetched}, deduplicated: {summary.total_fetched - summary.duplicates_removed})"
    )
    lines.append(f"- **Broadening Retries Used:** {int(state.get('retry_count', 0))}")

    broadened = list(state.get("broadened") or [])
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

    fetch_errors = list(state.get("fetch_errors") or [])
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
