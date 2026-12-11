"""Unit tests for confidence_for(), outlook signals, write_brief, output_guard, and rendering."""

from __future__ import annotations

import json
from collections import deque
from pathlib import Path
from typing import Any

from langgraph.graph import END, START, StateGraph

from scout import config
from scout.analysis.metrics import (
    compute_outlook_signals,
    confidence_for,
    resolve_metric_evidence,
)
from scout.analysis.render import render_brief_markdown, save_brief_outputs
from scout.graph import _route_after_output_guard, create_checkpointer
from scout.nodes.write_brief import output_guard_node, write_brief_node
from scout.schemas import (
    AnalysisSummary,
    EmployerFrequency,
    HiringOutlook,
    Insight,
    MarketBrief,
    OutputAudit,
    QuestionAnswer,
    Recommendations,
    RunNotes,
    SalaryBand,
    SalaryStats,
    SkillFrequency,
)
from scout.state import AgentState


def _sample_summary(*, salary_sample_count: int = 4, relevant: int = 40) -> AnalysisSummary:
    has_salary = salary_sample_count > 0
    return AnalysisSummary(
        total_fetched=50,
        duplicates_removed=2,
        relevant_postings=relevant,
        irrelevant_postings=8,
        confidence_level="High" if relevant >= 30 else "Low",
        salary_stats=SalaryStats(
            currency="INR",
            period="annual",
            sample_count=salary_sample_count,
            disclosed_count=salary_sample_count,
            disclosure_share_pct=round((salary_sample_count / relevant) * 100.0, 1) if relevant else 0.0,
            predicted_count=0,
            excluded_implausible_count=0,
            min=800000.0 if has_salary else None,
            p25=900000.0 if has_salary else None,
            median=1000000.0 if has_salary else None,
            p75=1100000.0 if has_salary else None,
            max=1400000.0 if has_salary else None,
            note=None if has_salary else "No disclosed non-predicted salaries.",
        ),
        top_skills=[
            SkillFrequency(skill="SQL", count=34, share_pct=85.0),
            SkillFrequency(skill="Python", count=28, share_pct=70.0),
            SkillFrequency(skill="Power BI", count=22, share_pct=55.0),
        ],
        top_employers=[
            EmployerFrequency(employer="Acme India", count=6),
            EmployerFrequency(employer="Beta Tech", count=4),
            EmployerFrequency(employer="Gamma Corp", count=3),
        ],
        seniority_counts={"mid": 24, "senior": 16},
        posting_age_median_days=8.5,
        posted_last_7_days_count=18,
        posted_last_7_days_share_pct=45.0,
        posted_last_30_days_count=36,
        posted_last_30_days_share_pct=90.0,
        recency_sample_size=relevant,
        employers_sample_size=36,
        skills_sample_size=relevant,
    )


class _FakeBriefLLM:
    def __init__(self, responses: dict[type, deque[Any]]) -> None:
        self._responses = responses

    def with_structured_output(self, schema):
        queue = self._responses[schema]

        class _Bound:
            def invoke(self, _messages):
                if not queue:
                    raise AssertionError(f"No queued mock response left for {schema.__name__}.")
                return queue.popleft()

        return _Bound()


def test_confidence_for_and_salary_sample_override() -> None:
    assert confidence_for(35, 0.80) == "High"
    assert confidence_for(35, 0.55) == "Medium"
    assert confidence_for(35, 0.30) == "Low"
    assert confidence_for(15, 0.90) == "Medium"
    assert confidence_for(4, 0.95) == "Low"

    summary = _sample_summary(salary_sample_count=4, relevant=40)
    sal_n, _ = resolve_metric_evidence("salary_stats.median", summary)
    skill_n, skill_cons = resolve_metric_evidence("top_skills", summary)
    assert sal_n == 4
    assert confidence_for(sal_n, 0.9) == "Low"
    assert skill_n == 40
    assert confidence_for(skill_n, skill_cons) == "High"


def test_compute_outlook_signals_and_empty_salary_guardrail() -> None:
    summary = _sample_summary(salary_sample_count=0, relevant=40)
    signals = compute_outlook_signals(summary)
    assert signals.posting_volume == 40
    assert signals.employer_concentration_pct == 32.5
    assert signals.pay_disclosure_share_pct == 0.0
    assert "proxy" in signals.proxy_caveat.lower()

    hallucinated_draft = MarketBrief(
        summary="Forty relevant postings were found in Bangalore. SQL and Python dominate employer demand.",
        insights=[
            Insight(
                statement="SQL appears in 85.0% of relevant postings.",
                confidence="Low",  # Deliberately wrong; write_brief_node must override to High!
                supporting_postings=1,
                evidence="top_skills[0] = SQL (34/40, 85.0%)",
                metric_key="top_skills",
            )
        ],
        recommendations=Recommendations(
            suggested_job_title="Data Analyst",
            # Deliberately invented salary band; write_brief_node must clear to None!
            salary_band=SalaryBand(min=900000, max=1200000, currency="INR", period="annual"),
            top_skills=["SQL", "Python", "Power BI"],
        ),
        hiring_outlook=HiringOutlook(
            rating="Competitive",
            reason="Multiple employers compete for SQL and Python analysts.",
            signals_used=["posting_volume", "top_skill_share_pct"],
        ),
        run_notes=RunNotes(postings_analysed=0),
    )

    fake_llm = _FakeBriefLLM({MarketBrief: deque([hallucinated_draft])})
    state: AgentState = {
        "raw_request": "Data Analyst, Bangalore",
        "role": "Data Analyst",
        "location": "Bangalore",
        "analysis_summary": summary,
        "retry_count": config.MAX_BROADEN_RETRIES,  # triggers target shortfall note when < 30; here 40 so no shortfall
        "questions_asked_and_answers": [QuestionAnswer(question="Which city?", answer="Bangalore")],
        "assumptions": ["Treated predicted salaries as undisclosed."],
        "warnings": [],
    }

    out = write_brief_node(state, llm_override=fake_llm)
    brief: MarketBrief = out["brief"]

    assert brief.insights[0].confidence == "High"
    assert brief.insights[0].supporting_postings == 40
    assert brief.recommendations.salary_band.min is None
    assert brief.recommendations.salary_band.max is None
    assert brief.run_notes.postings_analysed == 40
    assert len(brief.run_notes.questions_and_answers) == 1


def test_output_guard_regenerates_once_then_drops_unsupported_insight() -> None:
    summary = _sample_summary(salary_sample_count=12, relevant=18)

    bad_brief = MarketBrief(
        summary="Eighteen relevant postings exist in Bangalore. Demand centers on SQL and Python.",
        insights=[
            Insight(
                statement="SQL appears in 85.0% of postings.",
                confidence="Medium",
                supporting_postings=18,
                evidence="top_skills = SQL",
                metric_key="top_skills",
            ),
            Insight(
                statement="Unverified employer Google hired 999 people.",
                confidence="Medium",
                supporting_postings=18,
                evidence="invented",
                metric_key="top_employers",
            ),
        ],
        recommendations=Recommendations(
            suggested_job_title="Data Analyst",
            salary_band=SalaryBand(min=900000, max=1100000, currency="INR", period="annual"),
            top_skills=["SQL", "Python"],
        ),
        hiring_outlook=HiringOutlook(
            rating="Competitive",
            reason="Consistent employer demand across 18 openings.",
            signals_used=["posting_volume", "top_5_employers_share_pct"],
        ),
        run_notes=RunNotes(postings_analysed=18),
    )

    fake_llm = _FakeBriefLLM(
        {
            MarketBrief: deque([bad_brief, bad_brief]),
            OutputAudit: deque(
                [
                    OutputAudit(
                        passes=False,
                        unsupported_claims=["Unverified employer Google hired 999 people."],
                        number_mismatches=["999 not in analysis_summary"],
                    ),
                    OutputAudit(
                        passes=False,
                        unsupported_claims=["Unverified employer Google hired 999 people."],
                        number_mismatches=["999 not in analysis_summary"],
                    ),
                ]
            ),
        }
    )

    builder = StateGraph(AgentState)
    builder.add_node("write_brief_node", lambda s: write_brief_node(s, llm_override=fake_llm))
    builder.add_node("output_guard_node", lambda s: output_guard_node(s, llm_override=fake_llm))
    builder.add_edge(START, "write_brief_node")
    builder.add_edge("write_brief_node", "output_guard_node")
    builder.add_conditional_edges(
        "output_guard_node",
        _route_after_output_guard,
        {"write_brief_node": "write_brief_node", "render_and_save_node": END},
    )
    graph = builder.compile(checkpointer=create_checkpointer())

    res = graph.invoke(
        {
            "raw_request": "Data Analyst, Bangalore",
            "role": "Data Analyst",
            "location": "Bangalore",
            "analysis_summary": summary,
            "retry_count": config.MAX_BROADEN_RETRIES,
            "output_audit_retries": 0,
        },
        config={"configurable": {"thread_id": "step7-guard-retry"}},
    )

    assert res["output_audit_retries"] == 2  # 1 retry + final sanitize pass
    kept_statements = [ins.statement for ins in res["brief"].insights]
    assert "Unverified employer Google hired 999 people." not in kept_statements
    assert "SQL appears in 85.0% of postings." in kept_statements
    assert any("unsupported insights were removed" in w.lower() for w in res["warnings"])
    assert any("fewer postings than target; continued with what we had" in w.lower() for w in res["warnings"])


def test_render_and_save_brief_outputs(tmp_path: Path) -> None:
    summary = _sample_summary(salary_sample_count=12, relevant=40)
    brief = MarketBrief(
        summary="Forty relevant Data Analyst openings were found in Bangalore. Median annual pay is INR 1,000,000 across 12 disclosing postings.",
        insights=[
            Insight(
                statement="Median annual compensation is INR 1,000,000 across 12 disclosed postings.",
                confidence="Medium",
                supporting_postings=12,
                evidence="salary_stats.median = 1000000 (n=12)",
                metric_key="salary_stats.median",
            )
        ],
        recommendations=Recommendations(
            suggested_job_title="Data Analyst",
            salary_band=SalaryBand(min=900000, max=1100000, currency="INR", period="annual"),
            top_skills=["SQL", "Python"],
        ),
        hiring_outlook=HiringOutlook(
            rating="Competitive",
            reason="Demand spans 36 postings with 45.0% posted in the last 7 days.",
            signals_used=["posting_volume", "recent_7d_share_pct"],
        ),
        run_notes=RunNotes(
            postings_analysed=40,
            assumptions=["Normalized salaries to annual INR."],
            warnings=[],
        ),
    )

    md = render_brief_markdown(
        brief,
        summary,
        {"role": "Data Analyst", "location": "Bangalore", "retry_count": 0},
    )
    paths = save_brief_outputs("thread/test 1", brief, md, base_dir=tmp_path)

    json_file = Path(paths["brief_json"])
    md_file = Path(paths["brief_md"])
    assert json_file.is_file()
    assert md_file.is_file()
    loaded = json.loads(json_file.read_text(encoding="utf-8"))
    assert loaded["hiring_outlook"]["rating"] == "Competitive"
    assert "1,000,000" in md_file.read_text(encoding="utf-8")
