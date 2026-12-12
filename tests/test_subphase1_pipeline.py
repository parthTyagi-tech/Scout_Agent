"""Mock-only unit tests for Fix Plan 1 Sub-Phase 1.

Verifies:
- Disjoint pipeline reconciliation and strict stage isolation (F1, A4)
- Retry of failed/omitted extraction chunks without crashing or hiding failures (F1, A4)
- Separate per-query market open counts without summing variants (F2, A1)
- Fixed run_timestamp reproducibility across mocked future replay dates (A2)
- Zero-network / zero-LLM --use-cache CLI and helper replay (B8)
- Per-tier call caps, role labels, and type/status-code fallback classification (B5, B9)
"""

from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import pytest
from langchain_core.messages import AIMessage
from pydantic import ValidationError

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import run_cli
from scout import config
from scout.analysis import metrics
from scout.cache import replay_cached_analysis, save_run_cache
from scout.llm import get_usage_tracker
from scout.nodes.analysis import analyse_batch_node, fan_out_analysis_batches, merge_analysis_node
from scout.nodes.common import CallCapExceededError, classify_exception_reason, invoke_structured_with_fallback
from scout.nodes.fetch import dedupe_node, fetch_node
from scout.schemas import (
    BatchAnalysis,
    CurrencyDecision,
    PipelineCounts,
    Posting,
    PostingExtraction,
    RelevanceBatch,
    RelevanceDecision,
    SalaryDecision,
    SalaryNormalisation,
    SearchPlan,
    SkillAliasMapping,
    SkillCanonicalisation,
)


def _make_posting(pid: str, *, days_ago: int = 2, company: str = "Acme", title: str = "Data Analyst") -> Posting:
    created = datetime(2026, 12, 10, 12, 0, tzinfo=timezone.utc) - timedelta(days=days_ago)
    return Posting(
        id=pid,
        title=title,
        company=company,
        location="Bangalore",
        salary_min=800000.0,
        salary_max=1200000.0,
        salary_is_predicted=False,
        salary_currency="INR",
        created=created,
        description="Analyse SQL, Python, and Tableau dashboards for stakeholders.",
        url=f"https://www.adzuna.in/details/{pid}",
    )


def test_pipeline_stage_isolation_prevents_double_counting_and_reconciles() -> None:
    """Postings rejected in fetch_prefilter never enter extraction counts (A4, F1)."""
    p_dup = _make_posting("p1")
    p_prefilter_irr = _make_posting("p2", title="Truck Driver")
    p_ext_irr = _make_posting("p3", title="Senior HR Ops")
    p_rel = _make_posting("p4")
    p_fail = _make_posting("p5")

    all_fetched = [p_rel, p_dup, p_prefilter_irr, p_ext_irr, p_fail]
    deduped = [p_rel, p_prefilter_irr, p_ext_irr, p_fail]  # 1 duplicate removed (p1 vs p_rel if same? No, force explicit counts)

    # Suppose p2 was rejected in fetch_prefilter, yet a stale extraction for p2 also exists.
    stale_extractions = [
        PostingExtraction(
            posting_id="p2",
            is_relevant=False,
            relevance_reason="Stale extraction overlap",
            normalized_skills=[],
            seniority_guess="unspecified",
        ),
        PostingExtraction(
            posting_id="p3",
            is_relevant=False,
            relevance_reason="Wrong role family",
            normalized_skills=[],
            seniority_guess="mid",
        ),
        PostingExtraction(
            posting_id="p4",
            is_relevant=True,
            relevance_reason="Matches Data Analyst",
            normalized_skills=["SQL"],
            seniority_guess="mid",
        ),
    ]

    # Fan-out excludes prefilter_irrelevant_ids ("p2")
    sends = fan_out_analysis_batches(
        {
            "raw_request": "Data Analyst, Bangalore",
            "postings": deduped,
            "prefilter_irrelevant_ids": ["p2"],
            "relevant_posting_ids": ["p4", "p3", "p5"],
        }
    )
    sent_ids = [p.id for s in sends for p in s.arg["batch_postings"]]
    assert "p2" not in sent_ids
    assert set(sent_ids) == {"p4", "p3", "p5"}

    # Even when compute_analysis_summary receives overlapping stale extraction for p2, it isolates stages.
    summary = metrics.compute_analysis_summary(
        postings=deduped,
        extractions=stale_extractions,
        salary_decisions=[
            SalaryDecision(
                posting_id="p4",
                detected_period="annual",
                is_plausible=True,
                reason="Annual INR compensation.",
            )
        ],
        canonical_map={"SQL": "SQL"},
        target_currency="INR",
        total_fetched=len(all_fetched),
        duplicates_removed=1,
        reference_time=datetime(2026, 12, 11, 12, 0, tzinfo=timezone.utc),
        prefilter_irrelevant_ids=["p2"],
    )

    pc = summary.pipeline_counts
    assert pc is not None
    assert pc.raw_fetched == 5
    assert pc.duplicates_removed == 1
    assert pc.fetch_prefilter_irrelevant == 1
    assert pc.sent_to_extraction == 3
    assert pc.extraction_irrelevant == 1
    assert pc.extraction_failed == 1
    assert pc.relevant_analysed == 1
    assert pc.total_irrelevant == 2
    assert pc.reconciled_sum == 5
    assert pc.reconciled_ok is True


def test_reconciliation_mismatch_never_crashes_and_caps_confidence(tmp_path: Path, monkeypatch) -> None:
    """Forced count mismatch sets reconciled_ok=False, warning, and Low confidence without raising (A4)."""
    monkeypatch.setattr(config, "RUN_CACHE_DIR", str(tmp_path))
    get_usage_tracker().reset()

    postings = [_make_posting(f"m-{i}") for i in range(35)]
    extractions = [
        PostingExtraction(
            posting_id=p.id,
            is_relevant=True,
            relevance_reason="Relevant",
            normalized_skills=["SQL"],
            seniority_guess="mid",
        )
        for p in postings
    ]

    class _MockMergeLLM:
        def with_structured_output(self, schema):
            class _Bound:
                def invoke(self, _msgs):
                    if schema is SalaryNormalisation:
                        return SalaryNormalisation(
                            decisions=[
                                SalaryDecision(
                                    posting_id=p.id,
                                    detected_period="annual",
                                    is_plausible=True,
                                    reason="Annual INR.",
                                )
                                for p in postings
                            ]
                        )
                    if schema is SkillCanonicalisation:
                        return SkillCanonicalisation(
                            mappings=[SkillAliasMapping(raw_skill="SQL", canonical_skill="SQL")]
                        )
                    raise AssertionError(f"Unexpected schema: {schema}")

            return _Bound()

    # Deliberately corrupt raw_posting_count so counts cannot reconcile (35 unique != 100 raw with 0 dupes).
    out = merge_analysis_node(
        {
            "raw_request": "Data Analyst, Bangalore",
            "thread_id": "mismatch-thread",
            "postings": postings,
            "raw_posting_count": 100,
            "duplicates_removed": 0,
            "prefilter_irrelevant_ids": [],
            "batch_results": extractions,
            "currency_decision": CurrencyDecision(
                currency_code="INR",
                source="country_default",
                reason="India uses INR.",
            ),
        },
        llm_override=_MockMergeLLM(),
    )

    summary = out["analysis_summary"]
    assert summary.pipeline_counts is not None
    assert summary.pipeline_counts.reconciled_ok is False
    assert summary.pipeline_counts.mismatch_detail is not None
    assert summary.confidence_level == "Low"
    assert any("reconciliation mismatch" in w.lower() for w in out["warnings"])


def test_analyse_batch_retries_missing_ids_and_escalates_to_fallback() -> None:
    """Missing extraction IDs trigger smaller-chunk retries and fallback rescue cleanly (F1)."""
    get_usage_tracker().reset()
    postings = [_make_posting(f"r-{i}") for i in range(6)]

    class _PartialPrimaryLLM:
        def __init__(self) -> None:
            self.calls = 0

        def with_structured_output(self, schema):
            outer = self

            class _Bound:
                def invoke(self, _msgs):
                    outer.calls += 1
                    # Omit r-4 and r-5 on primary calls so fallback rescue handles them.
                    subset = [p for p in postings if p.id not in ("r-4", "r-5")]
                    return BatchAnalysis(
                        extractions=[
                            PostingExtraction(
                                posting_id=p.id,
                                is_relevant=True,
                                relevance_reason="Match",
                                normalized_skills=["Python"],
                                seniority_guess="mid",
                            )
                            for p in subset
                        ]
                    )

            return _Bound()

    class _FallbackLLM:
        def with_structured_output(self, schema):
            class _Bound:
                def invoke(self, _msgs):
                    return BatchAnalysis(
                        extractions=[
                            PostingExtraction(
                                posting_id=pid,
                                is_relevant=True,
                                relevance_reason="Rescued by fallback",
                                normalized_skills=["SQL"],
                                seniority_guess="mid",
                            )
                            for pid in ("r-4", "r-5")
                        ]
                    )

            return _Bound()

    res = analyse_batch_node(
        {
            "batch_postings": postings,
            "target_role": "Data Analyst",
            "target_location": "Bangalore",
            "target_seniority": None,
        },
        llm_override=_PartialPrimaryLLM(),
        fallback_llm_override=_FallbackLLM(),
    )
    ids = {ext.posting_id for ext in res["batch_results"]}
    assert ids == {p.id for p in postings}


def test_market_counts_kept_separate_and_never_summed_across_variants(monkeypatch) -> None:
    """Adzuna total_count stays per title variant in market_counts_by_query (F2, A1)."""
    get_usage_tracker().reset()
    plan = SearchPlan(
        title_variants=["Data Analyst", "Business Analyst"],
        location="Bangalore",
        country_code="in",
        date_range_days=30,
        target_postings=40,
    )

    class _ToolCallingLLM:
        def __init__(self) -> None:
            self.turn = 0

        def bind_tools(self, _tools):
            outer = self

            class _Bound:
                def invoke(self, _msgs):
                    outer.turn += 1
                    if outer.turn == 1:
                        return AIMessage(
                            content="",
                            tool_calls=[
                                {
                                    "id": "tc-1",
                                    "name": "search_jobs",
                                    "args": {
                                        "what": "Data Analyst",
                                        "where": "Bangalore",
                                        "country": "in",
                                        "page": 1,
                                    },
                                },
                                {
                                    "id": "tc-2",
                                    "name": "search_jobs",
                                    "args": {
                                        "what": "Business Analyst",
                                        "where": "Bangalore",
                                        "country": "in",
                                        "page": 1,
                                    },
                                },
                            ],
                        )
                    return AIMessage(content="Done fetching.")

            return _Bound()

    def _fake_fetch_single_page(**kwargs) -> tuple[list[Posting], int, str | None, str | None, list[str]]:
        what = kwargs.get("what", "")
        if what == "Data Analyst":
            return [_make_posting(f"da-{i}") for i in range(10)], 412, None, None, []
        return [_make_posting(f"ba-{i}", title="Business Analyst") for i in range(10)], 305, None, None, []

    monkeypatch.setattr("scout.tools._fetch_single_page", _fake_fetch_single_page)
    fetched = fetch_node(
        {"raw_request": "Data Analyst, Bangalore", "search_plan": plan},
        llm_override=_ToolCallingLLM(),
    )

    assert fetched["market_counts_by_query"] == {"Data Analyst": 412, "Business Analyst": 305}
    assert fetched["market_total_openings"] == 412  # Primary variant ONLY, never 412 + 305 = 717.
    assert len(fetched["raw_adzuna_responses"]) == 2
    assert isinstance(fetched["run_timestamp"], datetime)


def test_run_timestamp_and_use_cache_zero_network_zero_llm_replay(tmp_path: Path, monkeypatch) -> None:
    """--use-cache replay reproduces identical metrics on mocked future dates with 0 API calls (A2, B8)."""
    monkeypatch.setattr(config, "RUN_CACHE_DIR", str(tmp_path))
    get_usage_tracker().reset()

    fixed_run_ts = datetime(2026, 12, 10, 12, 0, tzinfo=timezone.utc)
    postings = [
        _make_posting("c1", days_ago=1),   # within 7 days of fixed_run_ts
        _make_posting("c2", days_ago=15),  # within 30 days, > 7 days
        _make_posting("c3", days_ago=35),  # > 30 days
    ]
    extractions = [
        PostingExtraction(
            posting_id=p.id,
            is_relevant=True,
            relevance_reason="Relevant match",
            normalized_skills=["SQL"],
            seniority_guess="mid",
        )
        for p in postings
    ]

    bundle_path = save_run_cache(
        "da-cache-test",
        {
            "run_timestamp": fixed_run_ts,
            "raw_request": "Data Analyst, Bangalore",
            "postings": postings,
            "all_fetched_postings": postings,
            "duplicate_postings": [],
            "raw_posting_count": 3,
            "duplicates_removed": 0,
            "relevant_posting_ids": ["c1", "c2", "c3"],
            "prefilter_irrelevant_ids": [],
            "market_counts_by_query": {"Data Analyst": 250},
            "market_total_openings": 250,
            "batch_results": extractions,
            "extraction_failed_ids": [],
            "salary_decisions": [
                SalaryDecision(
                    posting_id=p.id,
                    detected_period="annual",
                    is_plausible=True,
                    reason="Annual salary.",
                )
                for p in postings
            ],
            "skill_canonical_map": {"SQL": "SQL"},
            "currency_decision": CurrencyDecision(
                currency_code="INR",
                source="country_default",
                reason="India default.",
            ),
        },
    )
    assert bundle_path.is_file()

    def _forbid_call(*args, **kwargs):
        raise AssertionError("Live network/LLM calls are strictly forbidden during --use-cache replay!")

    with (
        patch("scout.tools.requests.get", side_effect=_forbid_call),
        patch("langchain.chat_models.init_chat_model", side_effect=_forbid_call),
    ):
        # Mock datetime.now inside metrics to simulate replaying 60 days later!
        class _FutureDatetime(datetime):
            @classmethod
            def now(cls, tz=None):
                return datetime(2027, 2, 10, 12, 0, tzinfo=tz or timezone.utc)

        monkeypatch.setattr(metrics, "datetime", _FutureDatetime)
        replay_one = replay_cached_analysis("latest")
        replay_cli = run_cli.run_cached_replay("latest")

    s1 = replay_one["analysis_summary"]
    s2 = replay_cli["analysis_summary"]
    assert s1.model_dump() == s2.model_dump()
    assert s1.posted_last_7_days_count == 1
    assert s1.posted_last_30_days_count == 2
    assert s1.posting_age_median_days == 15.0
    assert s1.market_total_openings == 250
    tracker = get_usage_tracker()
    assert tracker.adzuna_calls() == 0
    assert tracker.total_calls() == 0


def test_per_tier_caps_role_tracking_and_exception_fallback_classification(monkeypatch) -> None:
    """Fallback triggers classify via type/status_code only; per-tier caps abort safely (B5, B9)."""
    class _RateLimitErr(Exception):
        status_code = 429

    class _BadReqErr(Exception):
        status_code = 400

    class LengthFinishReasonError(Exception):
        status_code = 200

    class _ServerErr(Exception):
        def __init__(self) -> None:
            self.response = type("Resp", (), {"status_code": 503})()

    # Deliberately omit misleading strings — classification uses status_code / type only.
    assert classify_exception_reason(_RateLimitErr("opaque text")) == ("rate_or_tpm_limit", "_RateLimitErr", 429)
    assert classify_exception_reason(_BadReqErr("opaque text")) == ("invalid_request_or_schema_rejected", "_BadReqErr", 400)
    assert classify_exception_reason(LengthFinishReasonError("opaque")) == (
        "output_token_limit_truncated",
        "LengthFinishReasonError",
        200,
    )
    assert classify_exception_reason(_ServerErr()) == ("provider_server_error", "_ServerErr", 503)
    assert classify_exception_reason(TimeoutError("x")) == ("network_or_timeout", "TimeoutError", None)

    try:
        Posting.model_validate({"id": "", "title": "X"})
    except ValidationError as verr:
        assert classify_exception_reason(verr) == ("schema_validation_error", "ValidationError", None)

    from langchain_core.outputs import ChatGeneration, LLMResult

    tracker = get_usage_tracker()
    tracker.reset()
    tracker.for_role("cheap").on_llm_end(
        LLMResult(generations=[[ChatGeneration(message=AIMessage(content="ok"))]], llm_output={"model_name": config.CHEAP_LLM_MODEL}),
        run_id="r-cheap",
    )
    tracker.for_role("main").on_llm_end(
        LLMResult(generations=[[ChatGeneration(message=AIMessage(content="ok"))]], llm_output={"model_name": config.LLM_MODEL}),
        run_id="r-main",
    )
    tracker.for_role("fallback").on_llm_end(
        LLMResult(generations=[[ChatGeneration(message=AIMessage(content="ok"))]], llm_output={"model_name": config.FALLBACK_LLM_MODEL}),
        run_id="r-fallback",
    )
    assert tracker.calls_for_role("cheap") == 1
    assert tracker.calls_for_role("main") == 1
    assert tracker.calls_for_role("fallback") == 1

    monkeypatch.setattr(tracker, "calls_for_role", lambda role: config.MAX_MAIN_LLM_CALLS_PER_RUN if role == "main" else 0)
    with pytest.raises(CallCapExceededError):
        invoke_structured_with_fallback(
            SkillCanonicalisation,
            [],
            use_main_model=True,
        )


def test_http_400_and_length_error_escalate_immediately_without_primary_retries() -> None:
    """HTTP 400 and LengthFinishReasonError switch to fallback after 1 primary attempt, not 3."""
    get_usage_tracker().reset()

    class LengthFinishReasonError(Exception):
        status_code = 200

    class _FailingPrimary:
        def __init__(self) -> None:
            self.calls = 0

        def with_structured_output(self, _schema):
            outer = self

            class _Bound:
                def invoke(self, _msgs):
                    outer.calls += 1
                    raise LengthFinishReasonError("truncated")

            return _Bound()

    class _WorkingFallback:
        def with_structured_output(self, _schema):
            class _Bound:
                def invoke(self, _msgs):
                    return SkillCanonicalisation(
                        mappings=[SkillAliasMapping(raw_skill="SQL", canonical_skill="SQL")]
                    )

            return _Bound()

    primary = _FailingPrimary()
    warnings_out: list[str] = []
    res = invoke_structured_with_fallback(
        SkillCanonicalisation,
        [],
        llm_override=primary,
        fallback_llm_override=_WorkingFallback(),
        warnings_out=warnings_out,
    )
    assert primary.calls == 1  # Escalated immediately without wasted retry attempts
    assert res.mappings[0].canonical_skill == "SQL"
    assert any("output_token_limit_truncated" in w for w in warnings_out)


def test_dedupe_warning_labels_candidates_not_final_relevant() -> None:
    """Pre-filter sparse warning labels candidates distinctly from extraction relevant_analysed."""
    p = _make_posting("cand-1")

    class _RelLLM:
        def with_structured_output(self, _schema):
            class _Bound:
                def invoke(self, _msgs):
                    return RelevanceBatch(
                        decisions=[
                            RelevanceDecision(
                                posting_id="cand-1",
                                is_relevant=True,
                                reason="Matches role",
                            )
                        ]
                    )

            return _Bound()

    out = dedupe_node(
        {
            "raw_request": "Data Analyst, Bangalore",
            "postings": [p],
            "all_fetched_postings": [p],
            "raw_posting_count": 1,
            "retry_count": config.MAX_BROADEN_RETRIES,
        },
        llm_override=_RelLLM(),
    )
    assert any("candidate posting(s)" in w.lower() and "relevant posting(s)" not in w.lower() for w in out["warnings"])
