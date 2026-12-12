"""Independent stdlib-only verifier checking brief.json against evidence.json (F7, A5).

Strictly forbidden from importing ``scout.analysis.metrics`` or any shared
aggregation helper: re-implements every arithmetic calculation from scratch using
only ``evidence.json`` rows and its stored ``run_timestamp``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _compute_percentile(sorted_vals: list[float], q: float) -> float:
    """Independent linear-interpolation quantile implementation."""
    n = len(sorted_vals)
    if n == 0:
        raise ValueError("Cannot compute percentile of empty list.")
    if n == 1:
        return float(sorted_vals[0])
    pos = q * (n - 1)
    lo = int(pos)
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    return float(sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo]))


def _parse_iso_utc(value: str) -> datetime:
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def _approx_equal(a: float | None, b: float | None, tol: float = 0.05) -> bool:
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    return abs(float(a) - float(b)) <= tol


def verify_brief_data(
    brief: dict[str, Any],
    evidence: dict[str, Any],
) -> tuple[bool, list[str]]:
    """Recompute all counts, salaries, skills, employers, and recency independently from evidence."""
    mismatches: list[str] = []

    rows = list(evidence.get("rows") or [])
    evidence_ids = {str(r.get("id")) for r in rows}

    # 1. Reconcile pipeline counts independently from rows.
    duplicates_removed = sum(1 for r in rows if r.get("status") == "duplicate")
    prefilter_irrelevant = sum(
        1
        for r in rows
        if r.get("status") == "judged_irrelevant" and r.get("deciding_stage") == "fetch_prefilter"
    )
    extraction_irrelevant = sum(
        1
        for r in rows
        if r.get("status") == "judged_irrelevant" and r.get("deciding_stage") == "extraction"
    )
    extraction_failed = sum(1 for r in rows if r.get("status") == "extraction_failed")
    relevant_rows = [r for r in rows if r.get("status") == "relevant_analysed"]
    relevant_count = len(relevant_rows)
    total_irrelevant = prefilter_irrelevant + extraction_irrelevant
    raw_fetched = len(rows)
    sent_to_extraction = extraction_failed + extraction_irrelevant + relevant_count
    fetch_reconciled_sum = duplicates_removed + prefilter_irrelevant + sent_to_extraction
    reconciled_sum = duplicates_removed + extraction_failed + total_irrelevant + relevant_count
    if reconciled_sum != raw_fetched or fetch_reconciled_sum != raw_fetched:
        mismatches.append(
            f"Evidence row statuses do not reconcile: fetch_sum={fetch_reconciled_sum}, "
            f"total_sum={reconciled_sum}, len(rows)={raw_fetched}."
        )

    # Check against brief.metrics_summary and pipeline_counts.
    summary = brief.get("metrics_summary")
    if not isinstance(summary, dict):
        mismatches.append("brief.json missing metrics_summary object required for independent verification.")
        return False, mismatches

    def _check_int(field_label: str, expected: int, actual: Any) -> None:
        if actual != expected:
            mismatches.append(f"{field_label}: expected {expected} from evidence.json, brief has {actual}.")

    _check_int("metrics_summary.relevant_postings", relevant_count, summary.get("relevant_postings"))
    _check_int("metrics_summary.irrelevant_postings", total_irrelevant, summary.get("irrelevant_postings"))
    _check_int("metrics_summary.duplicates_removed", duplicates_removed, summary.get("duplicates_removed"))
    _check_int("metrics_summary.total_fetched", raw_fetched, summary.get("total_fetched"))
    _check_int(
        "run_notes.postings_analysed",
        relevant_count,
        (brief.get("run_notes") or {}).get("postings_analysed"),
    )

    pc = summary.get("pipeline_counts")
    if isinstance(pc, dict):
        _check_int("pipeline_counts.raw_fetched", raw_fetched, pc.get("raw_fetched"))
        _check_int("pipeline_counts.duplicates_removed", duplicates_removed, pc.get("duplicates_removed"))
        _check_int(
            "pipeline_counts.fetch_prefilter_irrelevant",
            prefilter_irrelevant,
            pc.get("fetch_prefilter_irrelevant"),
        )
        if pc.get("sent_to_extraction") is not None:
            _check_int("pipeline_counts.sent_to_extraction", sent_to_extraction, pc.get("sent_to_extraction"))
        _check_int("pipeline_counts.extraction_failed", extraction_failed, pc.get("extraction_failed"))
        _check_int("pipeline_counts.extraction_irrelevant", extraction_irrelevant, pc.get("extraction_irrelevant"))
        _check_int("pipeline_counts.relevant_analysed", relevant_count, pc.get("relevant_analysed"))
        if pc.get("reconciled_ok") is not True:
            mismatches.append(f"pipeline_counts.reconciled_ok is not True ({pc.get('mismatch_detail')}).")
        if pc.get("fetch_reconciled_ok") is False or pc.get("extraction_reconciled_ok") is False:
            mismatches.append("Dual-stage pipeline reconciliation flags indicate mismatch.")

    # 2. Recompute recency metrics relative to evidence run_timestamp.
    run_ts_raw = evidence.get("run_timestamp") or summary.get("run_timestamp")
    if run_ts_raw:
        run_ts = _parse_iso_utc(str(run_ts_raw))
        ages_days: list[float] = []
        last_7 = 0
        last_30 = 0
        for row in relevant_rows:
            created_raw = row.get("created")
            if not created_raw:
                continue
            age = max(0.0, (run_ts - _parse_iso_utc(str(created_raw))).total_seconds() / 86400.0)
            ages_days.append(age)
            if age <= 7.0:
                last_7 += 1
            if age <= 30.0:
                last_30 += 1

        exp_median_age = round(_compute_percentile(sorted(ages_days), 0.5), 1) if ages_days else None
        exp_7_share = round((last_7 / relevant_count) * 100.0, 1) if relevant_count > 0 else 0.0
        exp_30_share = round((last_30 / relevant_count) * 100.0, 1) if relevant_count > 0 else 0.0

        _check_int("metrics_summary.posted_last_7_days_count", last_7, summary.get("posted_last_7_days_count"))
        _check_int("metrics_summary.posted_last_30_days_count", last_30, summary.get("posted_last_30_days_count"))
        if not _approx_equal(exp_7_share, summary.get("posted_last_7_days_share_pct"), tol=0.15):
            mismatches.append(
                f"posted_last_7_days_share_pct mismatch: {summary.get('posted_last_7_days_share_pct')} != {exp_7_share}"
            )
        if not _approx_equal(exp_30_share, summary.get("posted_last_30_days_share_pct"), tol=0.15):
            mismatches.append(
                f"posted_last_30_days_share_pct mismatch: {summary.get('posted_last_30_days_share_pct')} != {exp_30_share}"
            )
        if not _approx_equal(exp_median_age, summary.get("posting_age_median_days"), tol=0.15):
            mismatches.append(
                f"posting_age_median_days mismatch: {summary.get('posting_age_median_days')} != {exp_median_age}"
            )

    # 3. Recompute salary stats and Q1-Q3 recommendations independently.
    predicted_count = 0
    disclosed_count = 0
    annual_vals: list[float] = []
    for row in relevant_rows:
        raw_sal = row.get("raw_salary") or {}
        is_pred = bool(raw_sal.get("is_predicted"))
        has_raw = raw_sal.get("min") is not None or raw_sal.get("max") is not None
        if is_pred:
            predicted_count += 1
        elif has_raw:
            disclosed_count += 1
            ann = row.get("annual_normalised_salary")
            if ann is not None:
                annual_vals.append(round(float(ann), 2))

    exp_disc_share = round((disclosed_count / relevant_count) * 100.0, 1) if relevant_count > 0 else 0.0
    exp_excl = disclosed_count - len(annual_vals)
    sal_stats = summary.get("salary_stats") or {}
    _check_int("salary_stats.predicted_count", predicted_count, sal_stats.get("predicted_count"))
    _check_int("salary_stats.disclosed_count", disclosed_count, sal_stats.get("disclosed_count"))
    _check_int("salary_stats.sample_count", len(annual_vals), sal_stats.get("sample_count"))
    _check_int("salary_stats.excluded_implausible_count", exp_excl, sal_stats.get("excluded_implausible_count"))
    if not _approx_equal(exp_disc_share, sal_stats.get("disclosure_share_pct"), tol=0.15):
        mismatches.append(
            f"salary_stats.disclosure_share_pct mismatch: {sal_stats.get('disclosure_share_pct')} != {exp_disc_share}"
        )

    rec_band = ((brief.get("recommendations") or {}).get("salary_band")) or {}
    if annual_vals:
        s_vals = sorted(annual_vals)
        exp_min = round(s_vals[0], 2)
        exp_p25 = round(_compute_percentile(s_vals, 0.25), 2)
        exp_med = round(_compute_percentile(s_vals, 0.50), 2)
        exp_p75 = round(_compute_percentile(s_vals, 0.75), 2)
        exp_max = round(s_vals[-1], 2)
        exp_iqr = round(exp_p75 - exp_p25, 2)
        for k, exp_v in [("min", exp_min), ("p25", exp_p25), ("median", exp_med), ("p75", exp_p75), ("max", exp_max)]:
            if not _approx_equal(exp_v, sal_stats.get(k), tol=1.0):
                mismatches.append(f"salary_stats.{k} mismatch: {sal_stats.get(k)} != {exp_v}")
        if sal_stats.get("iqr") is not None and not _approx_equal(exp_iqr, sal_stats.get("iqr"), tol=1.0):
            mismatches.append(f"salary_stats.iqr mismatch: {sal_stats.get('iqr')} != {exp_iqr}")
        if not _approx_equal(exp_p25, rec_band.get("min"), tol=1.0):
            mismatches.append(f"recommendations.salary_band.min ({rec_band.get('min')}) != Q1 ({exp_p25})")
        if not _approx_equal(exp_p75, rec_band.get("max"), tol=1.0):
            mismatches.append(f"recommendations.salary_band.max ({rec_band.get('max')}) != Q3 ({exp_p75})")
        _check_int("recommendations.salary_band.sample_count", len(annual_vals), rec_band.get("sample_count"))
    else:
        for k in ("min", "p25", "median", "p75", "max"):
            if sal_stats.get(k) is not None:
                mismatches.append(f"salary_stats.{k} must be null when annual salary sample is empty.")
        if rec_band.get("min") is not None or rec_band.get("max") is not None:
            mismatches.append("recommendations.salary_band must be null when no disclosed salary exists.")

    # 4. Recompute top technical skills and general competencies (once per posting).
    tech_counter: Counter[str] = Counter()
    gen_counter: Counter[str] = Counter()
    for row in relevant_rows:
        for t in set(row.get("technical_skills") or []):
            tech_counter[t] += 1
        for g in set(row.get("general_competencies") or []):
            gen_counter[g] += 1

    def _verify_skill_list(label: str, reported: list[dict[str, Any]], counter: Counter[str]) -> None:
        if not reported:
            return
        ranked = sorted(counter.items(), key=lambda pair: (-pair[1], pair[0].casefold()))
        expected_slice = ranked[: len(reported)]
        for idx, item in enumerate(reported):
            exp_name, exp_cnt = expected_slice[idx]
            exp_share = round((exp_cnt / relevant_count) * 100.0, 1) if relevant_count > 0 else 0.0
            if item.get("skill") != exp_name or item.get("count") != exp_cnt or not _approx_equal(
                exp_share, item.get("share_pct"), tol=0.15
            ):
                mismatches.append(
                    f"{label}[{idx}] mismatch: got {item}, expected ({exp_name}, {exp_cnt}, {exp_share}%)."
                )
            item_pids = list(item.get("posting_ids") or [])
            if item_pids and len(item_pids) != exp_cnt:
                mismatches.append(
                    f"{label}[{idx}].posting_ids length ({len(item_pids)}) != expected count ({exp_cnt})."
                )

    _verify_skill_list("top_skills", list(summary.get("top_skills") or []), tech_counter)
    _verify_skill_list(
        "top_general_competencies",
        list(summary.get("top_general_competencies") or []),
        gen_counter,
    )

    # 5. Recompute employer counts and top shares independently.
    emp_counter: Counter[str] = Counter()
    for row in relevant_rows:
        comp = str(row.get("company") or "").strip()
        if comp and comp.casefold() != "unknown":
            emp_counter[comp] += 1
    ranked_emp = sorted(emp_counter.items(), key=lambda pair: (-pair[1], pair[0].casefold()))
    reported_emp = list(summary.get("top_employers") or [])
    for idx, item in enumerate(reported_emp):
        exp_emp, exp_cnt = ranked_emp[idx]
        if item.get("employer") != exp_emp or item.get("count") != exp_cnt:
            mismatches.append(f"top_employers[{idx}] mismatch: got {item}, expected ({exp_emp}, {exp_cnt}).")

    # 6. Check insight posting_ids & evidence_n/sample_n traceability against evidence_ids.
    for idx, ins in enumerate(list(brief.get("insights") or [])):
        pids = list(ins.get("posting_ids") or [])
        unknown_pids = [pid for pid in pids if str(pid) not in evidence_ids]
        if unknown_pids:
            mismatches.append(f"insights[{idx}].posting_ids contains unknown IDs: {unknown_pids[:5]}")
        if pids and len(pids) != ins.get("supporting_postings"):
            mismatches.append(
                f"insights[{idx}] len(posting_ids)={len(pids)} != supporting_postings={ins.get('supporting_postings')}"
            )
        if ins.get("evidence_n") is not None and ins.get("evidence_n") != ins.get("supporting_postings"):
            mismatches.append(
                f"insights[{idx}].evidence_n ({ins.get('evidence_n')}) != supporting_postings ({ins.get('supporting_postings')})"
            )
        if ins.get("sample_n") is not None and ins.get("sample_n") != relevant_count:
            mismatches.append(
                f"insights[{idx}].sample_n ({ins.get('sample_n')}) != relevant_count ({relevant_count})"
            )

    return len(mismatches) == 0, mismatches


def verify_brief_files(brief_json_path: str | Path, evidence_json_path: str | Path) -> tuple[bool, list[str]]:
    """Load brief.json and evidence.json from disk and verify independently."""
    brief_data = json.loads(Path(brief_json_path).read_text(encoding="utf-8"))
    evidence_data = json.loads(Path(evidence_json_path).read_text(encoding="utf-8"))
    return verify_brief_data(brief_data, evidence_data)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Independently verify brief.json against evidence.json using only arithmetic."
    )
    parser.add_argument(
        "target",
        type=str,
        help="Path to outputs/<thread_id>/ directory OR path to brief.json.",
    )
    parser.add_argument(
        "evidence",
        type=str,
        nargs="?",
        default=None,
        help="Optional path to evidence.json when target is brief.json.",
    )
    args = parser.parse_args()

    target_path = Path(args.target)
    if target_path.is_dir():
        brief_path = target_path / "brief.json"
        evidence_path = target_path / "evidence.json"
    else:
        brief_path = target_path
        evidence_path = Path(args.evidence) if args.evidence else brief_path.parent / "evidence.json"

    ok, mismatches = verify_brief_files(brief_path, evidence_path)
    if ok:
        print(f"PASS: {brief_path} verified against {evidence_path} (0 mismatches).")
        return 0
    print(f"FAIL: {len(mismatches)} mismatch(es) between {brief_path} and {evidence_path}:")
    for err in mismatches:
        print(f"  - {err}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
