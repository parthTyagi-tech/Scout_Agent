# Diagnostic Report: Talent Market Scout Agent (`Data Analyst, Bangalore`)

**Audited Run:** `outputs/231ed304-0d9d-4dc2-a216-dd5c0f8b5ee7/` (`brief.json`, `brief.md`, generated `2026-12-12 03:14:28`)  
**Cache Check:** Only `brief.json` and `brief.md` exist on disk under `outputs/`. Raw fetched postings, per-posting extractions, `salary_decisions`, and `skill_canonical_map` were **not** saved to disk (`src/scout/analysis/render.py:save_brief_outputs`).

---

## D1. Pipeline Counts & Unaccounted Postings

- **Observed Numbers (`brief.md:23, 31, 37`):**
  - `Raw fetched: 50`, `Duplicates removed: 1`, `Deduplicated: 49`.
  - Warning: `"Partial batch analysis: extracted 41 of 49 postings (LLM call cap or extraction error)."`
  - Metrics: `Relevant Postings: 40`, `Filtered irrelevant: 9`.
  - Unaccounted gap: `49 - 41 = 8` postings were never extracted, yet `relevant (40) + irrelevant (9) = 49`.
- **Root Causes Confirmed in Code:**
  1. **Silent misclassification of unextracted postings as irrelevant (`src/scout/analysis/metrics.py:compute_analysis_summary`, lines 206–212):**
     ```python
     for posting in postings:
         ext = extraction_by_id.get(posting.id)
         if ext is not None and ext.is_relevant:
             relevant_postings.append(posting)
             relevant_extractions.append(ext)
         else:
             irrelevant_count += 1
     ```
     Because `ext is None` enters the `else` branch, all **8 unextracted postings** were silently added to `irrelevant_count` (`1` judged irrelevant + `8` `ext is None` = `9`).
  2. **Missing extraction completeness validation & early `break` (`src/scout/nodes/analysis.py:analyse_batch_node`, lines 98–120):**
     - `BatchAnalysis` does not assert that every `posting_id` in `sub_batch` (12 postings) was returned by the LLM; omitted IDs are dropped silently without retry.
     - If a sub-batch raises `(CallCapExceededError, RuntimeError)`, `analyse_batch_node` executes `break` (line 118), abandoning that sub-batch and any remaining sub-batches.
  3. **`40` vs `target_postings`:** `SearchPlan.target_postings` defaulted to `ADZUNA_DEFAULT_TARGET_POSTINGS = 40` (`src/scout/config.py:95`), while `fetch_node` requested `results_per_page = 50` (`src/scout/nodes/fetch.py:93`). Receiving 50 -> 1 duplicate -> 49 -> 8 missing extractions -> 1 irrelevant -> `40` relevant is a coincidence, not capping, though `target_postings=40` stops multi-page fetches at 40.

---

## D2. Demand & Market Size vs. Sample Size

- **Confirmed Defect:** The brief treats the sampled count (`40`) as if it were the total market size.
  - `outputs/231ed304-.../brief.md:7` states: `"Healthy posting volume of 40 relevant opportunities with moderate recent activity indicates active market competition."`
- **Code Evidence:**
  - `src/scout/tools.py:search_jobs` (lines 370–374) returns `"total_count": total_count` (Adzuna's `payload["count"]`, e.g., `212` observed in Step 3 for `"Data Analyst, Bangalore"`).
  - `src/scout/nodes/fetch.py:fetch_node` (line 186) passes `"total_available"` only inside the ephemeral `ToolMessage` to the LLM, **never** storing it in `AgentState` (`src/scout/state.py`) or `AnalysisSummary` (`src/scout/schemas.py`).
  - `src/scout/analysis/metrics.py:compute_outlook_signals` (line 381) sets `posting_volume=relevant` (sample size `40`), so both the brief and the outlook treat sample size as market volume.

---

## D3. Confidence Tagging & Sample Size Mismatches

- **Observed Tags (`brief.json:4-31`, `brief.md:12-16, 24`):**
  1. **Overall Confidence (`brief.md:24`): `High`** — produced by `determine_confidence(40)` (`src/scout/analysis/metrics.py:59-65, 263`), which checks **only** `relevant_count >= 30`, ignoring the `Low` salary insight (`n=6`) and the `"Partial batch analysis: extracted 41 of 49 postings"` warning.
  2. **`top_skills` (`Data Analysis`, 28/40 = `70.0%`): `High`, `n=40`** — `resolve_metric_evidence("top_skills", summary)` (`metrics.py:354-357`) uses `top_skills[0].share_pct / 100.0 = 0.70 >= 0.70`, passing `confidence_for(40, 0.70) -> High`. (Only reached `High` because a broad umbrella phrase `"Data Analysis"` hit 70%.)
  3. **`salary_stats.disclosure_share_pct` (`15.0%`): `Low`, `n=6`** — `resolve_metric_evidence` (`metrics.py:342-347`) sets `n = summary.salary_stats.disclosed_count (6)` and `consistency = 0.15`. **Mismatch:** the `15.0%` share (`6 / 40`) is computed over all `40` relevant postings (`n=40`), whereas salary amount statistics (`min`/`p25`/`median`/`p75`/`max`) rest on `n=6`.
  4. **`posted_last_7_days_share_pct` (`15/40 = 37.5%`): `High`, `n=40`** — `resolve_metric_evidence` (`metrics.py:349-352`) uses `posted_last_30_days_share_pct / 100.0` (`100% -> 1.0`) as consistency for a **7-day** metric, inflating it to `High` despite a 37.5% 7-day share and missing 8 postings.
  5. **`top_employers` (`Eurofins GSC IT DC`, 3/40 vs. runners-up 2/40): `High`, `n=40`** — `resolve_metric_evidence` (`metrics.py:359-362`) computes `consistency = min(1.0, employers_sample_size / relevant_postings) = 40/40 = 1.0`. It measures only whether `company != "Unknown"`, completely ignoring that the market is highly fragmented (leader is only `7.5%`, gap over runner-up is 1 posting).

---

## D4. Hiring Outlook

- **Code Evidence (`src/scout/analysis/metrics.py:compute_outlook_signals`, lines 373–393; `src/scout/nodes/write_brief.py:137-138`):**
  - Inputs passed to main LLM (`OutlookSignals`): `posting_volume` (actually sample `40`), `employer_concentration_pct` (`17.5%` from top 3: `3+2+2=7 / 40`), `distinct_top_employers_count` (`10`), `recent_7d_share_pct` (`37.5%`), `recent_30d_share_pct` (`100.0%`), `pay_disclosure_share_pct` (`15.0%`), `skill_breadth_count` (`10`), `top_skill_share_pct` (`70.0%`), and `proxy_caveat`.
- **Confirmed Gaps:**
  - `brief.md:7` states: `"Competitive — Healthy posting volume of 40 relevant opportunities with moderate recent activity indicates active market competition."`
  - It treats sample size (`40`) as market posting volume.
  - Although `proxy_caveat` is passed to the prompt, **neither `brief.json` nor `brief.md` states** that candidate supply and time-to-hire were not measured (`output_guard_node` does not check for this limitation).
  - Prompt does not prevent high posting volume alone from being treated as `Hard to fill`, nor require citing at least two computed signals.

---

## D5. Salary Computation & Recommendation Band

- **Code Evidence (`src/scout/analysis/metrics.py:compute_salary_stats`, lines 68–143; `src/scout/nodes/write_brief.py:133-136, 193-204`; `src/scout/analysis/render.py:12-18, 67-71`):**
  - **Recommended Band Defect Confirmed (`brief.json:35-41`, `brief.md:19`):** `brief.md:19` outputs `INR 600,000 - 1,950,000 (annual)`, which is **Min to Max**, not **Q1 to Q3 (`P25 1,100,000` to `P75 1,562,500`)**! Neither `write_brief_node`'s prompt nor `_build_deterministic_minimal_brief` (`write_brief.py:194`) instructs or enforces P25–P75.
  - **Disclosure & Predicted Salaries:** `6` of `40` relevant postings (`15.0%`) disclosed non-predicted pay. Predicted salaries are excluded (`src/scout/tools.py:217-221`, `metrics.py:81`).
  - **Period Normalization:** Cheap LLM classifies `SalaryDecision.detected_period` (`analysis.py:124-174`); `metrics.py:annualize_salary` converts using `config.py:84-87` (`WORK_HOURS_PER_YEAR=2080`, `WORK_DAYS_PER_YEAR=260`, `WORK_WEEKS_PER_YEAR=52`, `MONTHS_PER_YEAR=12`).
  - **Small-sample Visibility:** `n=6` is shown on `Computed Market Metrics` (`brief.md:26`), but **missing** on `Recommendations -> Recommended Salary Band`, **missing** on the Streamlit header card (`app/streamlit_app.py:299-304`), and no small-sample caveat is required when `n < 30`.

---

## D6. Skills Extraction, Canonicalisation & Snippet Truncation

- **Counting & Alias Merging:**
  - Skills ARE counted at most once per posting (`metrics.py:compute_skill_frequencies`, lines 158–168).
  - Aliases ARE merged via ONE cheap-LLM `SkillCanonicalisation` pass (`analysis.py:_canonicalise_skills_once`, lines 177–226), with zero hardcoded alias tables.
  - However, `skill_canonical_map` is never exported in `brief.json` or an evidence file, so merges are invisible to reviewers.
- **Why Broad Topics Appeared (`Data Analysis` 70%, `Data Engineering` 25%, `Reporting` 17.5%, `Artificial Intelligence` 10%):**
  1. **Vague extraction prompt (`analysis.py:77`):** `"Extract distinct technical/domain skills mentioned in the posting into normalized_skills"` does not instruct the LLM to extract **only specific tools, technologies, methods, and certifications explicitly written in the text**, nor prohibit broad domain umbrellas inferred from the job title, nor separate **technical skills** from **general responsibilities/competencies** (`Reporting`, `Data Analysis`).
  2. **Snippet truncation (`tools.py:229`, `config.py:119`):** Adzuna's search API returns ~450–500 character snippets (truncated mid-sentence with `…`), and `ANALYSIS_DESCRIPTION_MAX_CHARS = 500`. Neither average description length nor a snippet-truncation caveat is computed or surfaced.

---

## D7. Traceability & Verifiability

- **Confirmed Defect:** No posting-level evidence file (`evidence.json` / `evidence.csv`) is written; only `brief.json` and `brief.md` exist (`render.py:save_brief_outputs`).
- `Insight` (`schemas.py:456-468`) carries `metric_key` and `supporting_postings`, but **no list of `posting_ids`**.
- No `verify_brief.py` exists to recompute metrics from raw/posting-level evidence and assert consistency.

---

## D8. Brief JSON vs. Markdown Consistency

- **Confirmed Architecture Gap (`src/scout/analysis/render.py:21-125`):**
  - `brief.md` is **not** rendered solely from `brief.json`.
  - `render_brief_markdown(brief, summary, state)` mixes three sources: `MarketBrief` (`brief`), `AnalysisSummary` (`summary`, for `Computed Market Metrics`), and `AgentState` (`state`, for `retry_count`, `broadened`, `fetch_errors`).
  - Meanwhile, `save_brief_outputs` serializes **only** `MarketBrief` into `brief.json` (`render.py:146`), so `brief.json` is missing the `Computed Market Metrics` and `Data Quality & Limitations` figures present in `brief.md`.
  - Similarly, `app/streamlit_app.py:293-315` reads header cards from `summary` and `brief` separately rather than from one unified `brief.json` payload.

---

## D9. Model Usage & Fallback Frequency

- **Observed Usage (`outputs/231ed304-...` reported by user):**
  - `openai/gpt-oss-20b`: 14 calls (**cheap** tier: guards, intake, clarity, resolutions, plan, fetch tool-calling, relevance, batch extraction, salary/skill normalisation, output guard).
  - `gemini-flash-lite-latest`: 3 calls (**fallback** tier).
  - `gemini-2.5-flash`: 1 call (**main** tier: `write_brief_node`).
- **Why Fallback Fired 3 Times (`src/scout/nodes/common.py:72-122`, `src/scout/llm.py:37-158`):**
  - Groq's free `on_demand` tier caps `openai/gpt-oss-20b` at **8,000 tokens per minute (TPM)**. Multiple sequential 12-posting `BatchAnalysis` and 25-posting `RelevanceBatch` calls within one minute trigger HTTP `429` (TPM limit) or `413` (`_is_quota_or_size_error` in `common.py:38-46`), immediately escalating to `FALLBACK_LLM_MODEL` (`gemini-flash-lite-latest`).
  - `ModelUsageTracker.print_summary()` (`llm.py:143-157`) prints only raw model names—not model roles (`cheap`, `main`, `fallback`)—and `common.py` does not record fallback trigger counts or reasons (`429`/`413` vs `ValidationError`) in `AgentState` or `RunNotes`.

---

## D10. Run Notes & Trivial Insights

- **Confirmed Defects (`brief.md:14, 25, 27, 30-37`):**
  1. **Trivial recency metric (`brief.md:25`):** `"40 (100.0%) in last 30 days"` is a tautology because `SearchPlan.date_range_days = 30` passed `max_days_old = 30` to Adzuna.
  2. **Searched role as #1 skill (`brief.md:20, 27`):** `"Data Analysis"` appears as the #1 recommended skill (`70.0%`) for a `"Data Analyst"` search.
  3. **Missing run-note disclosures (`write_brief.py:49-90`):** `RunNotes` does not record whether Pause 2 plan approval (`plan_approved` / `plan_edits`) ran, nor does it explicitly report `predicted_count` when 0 predicted salaries were excluded (vs >0).

---

## Severity & Resolution Summary

| ID | Issue | Severity | Needs Recalculation Only vs. New Fetch |
| --- | --- | --- | --- |
| D1 | 8 unextracted postings silently miscounted as `irrelevant_postings`; no completeness retry; `break` drops batches | **Blocker** | New fetch (since raw postings/extractions were not cached on disk) + code fix; future runs cached |
| D7 | No `evidence.json`, no `posting_ids` per insight, no `verify_brief.py` arithmetic verifier | **Major** | Code fix + new fetch once (then reproducible offline from cache) |
| D5 | Recommended salary band uses `min–max` (`600k–1,950k`) instead of `Q1–Q3` (`1,100k–1,562.5k`); missing `n` on band/header & small-sample caveat | **Major** | Recalculation / template + prompt fix (uses same postings once cached) |
| D2 | `total_count` (Adzuna market total) discarded; brief & outlook treat sample size `40` as market size | **Major** | New fetch (to capture `total_count`) + state/brief schema update |
| D3 | Weak employer leader (`3/40`), 7d recency, and overall confidence tagged `High`; disclosure share uses `n=6` instead of `n=40`; overall confidence ignores `Low` components/warnings | **Major** | Recalculation fix in `metrics.py` |
| D6 | Extraction prompt yields broad domain topics (`Data Analysis`, `Data Engineering`) instead of specific technical tools; no technical vs. general split; no snippet-length warning or exported alias map | **Major** | Re-extraction on cached postings once cached (no Adzuna re-fetch needed after caching) |
| D4 | Outlook treats sample volume as market size; does not require >=2 signals or surface supply/time-to-hire limitation in brief/guard | **Moderate** | Recalculation + brief/guard prompt & schema fix |
| D8 | `brief.md` reads from `MarketBrief` + `AnalysisSummary` + `AgentState` instead of `brief.json` alone; `brief.json` lacks computed metrics & data quality | **Moderate** | Schema + template refactor (`brief.md` rendered solely from enriched `brief.json`) |
| D9 | Usage summary omits role labels (`cheap`/`main`/`fallback`) and fallback trigger counts/reasons | **Moderate** | Code fix in `llm.py` & `common.py` |
| D10 | Trivial 30-day 100% recency & role-name-as-skill surfaced; plan approval & predicted-salary policy omitted from `run_notes` | **Minor** | Prompt + `run_notes` + renderer cleanup |
