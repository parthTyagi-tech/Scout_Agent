# Talent Market Brief: Data Analyst (Bangalore, India)

## A. Executive Summary
This market brief evaluates the original user intent of Data Analyst in Bangalore against the actual retrieval scope covering title variants in Bangalore over a 30-day search window. The API reported 212 search matches, from which 43 candidates were sent to extraction, resulting in 32 relevant analysed postings.

- **Original User Intent:** Data Analyst in Bangalore
- **Actual Retrieval Scope:** title variants searched: Data Analyst, Business Data Analyst, Data Analyst (Analytics); target search scope: Bangalore, India; Adzuna API `where` parameter(s) executed: Bangalore; search window: last 30 days; analysed posting locations: Bangalore, Karnataka, Richmond Town, Bangalore
- **API-Reported Search Count:** 212 (query: `Data Analyst`, where: `Bangalore`, last 30d; Adzuna indexed search matches for query 'Data Analyst' (where='Bangalore', max_days_old=30; not filtered for relevance, not deduplicated across title variants))
- **Unique Sampled Postings:** 49 (raw fetched: 50, duplicates removed: 1)
- **Relevant Analysed Postings:** 32 (sent to extraction: 43)
- **Overall Confidence:** Low

## B. Hiring Outlook
**Competitive** (Provisional demand-side classification) — Moderate posting volume with a fragmented employer market structure and limited salary disclosure.
- **Supporting Signal Keys:** posting_volume, employer_market_structure, pay_disclosure_share_pct
- **Supporting Metrics:** relevant_postings=32, top_5_employers_share=21.9% (fragmented), recent_7d_share=28.1%, pay_disclosure_share=12.5%
- **Explicit Limitations:** Candidate supply, applicant volume, and actual time-to-hire were not measured. This classification is inferred strictly from available job-posting and employer-distribution signals.

## C. Key Market Insights
| Insight | Confidence | Evidence n | Sample n | API Count | Evidence | Confidence Explanation |
| --- | --- | ---: | ---: | ---: | --- | --- |
| Market total openings reported by the API for the search query reach 212 postings. | Medium | 0 | 32 | 212 | API-reported search count is 212 total openings. | API-reported search count=212 (query='Data Analyst'); sample coverage n=32 (65.3% relevant) -> Medium |
| Relevant analysed postings total 32 out of the fetched sample. | Medium | 32 | 32 | — | Relevant postings count is 32. | Relevant volume n=32 of 49 evaluated (relevance ratio=0.653) -> Medium |
| Salary disclosure is observed in 12.5% of the relevant analysed postings. | Medium | 32 | 32 | — | Salary disclosure share percentage is 12.5%. | Pay disclosure share measured over relevant sample n=32 (High >= 30, Medium >= 10) [capped from High (warnings present)] |
| The median annual salary stands at INR 1350000.0 based on available disclosed data. | Low | 4 | 32 | — | Median salary is INR 1350000.0. | Disclosed salary evidence_n=4 of sample_n=32 (High >= 30, Medium >= 10), IQR consistency=0.472 |
| SQL is the top technical skill, appearing in 4 postings. | Low | 4 | 32 | — | SQL appears in 4 postings. | Skill 'SQL' evidence_n=4 of sample_n=32 (12.5%) -> Low [capped at Medium (truncated Adzuna snippets; avg_len=500.0 <= 500)] |
| The top 5 employers account for 21.9% of the market share, showing a fragmented employer structure. | Low | 32 | 32 | — | Top 5 employers share percentage is 21.9%. | Employer concentration (fragmented): n=32, top_5_share=21.9% (consistency=0.219) -> Low |

## D. Recommendations
- **Suggested Job Title:** Data Analyst
- **Recommended Salary Range (Q1-Q3):** INR 975,000 - 1,687,500 (annual, Q1-Q3 IQR, n=4) [full range context: INR 600,000 - 1,950,000]
- **Salary Sample Size:** n = 4
- **Top Technical Skills (Confidence: Low):** SQL, Artificial Intelligence, Power BI, Python, API, Databricks, DAX, ERP, LIMS, Microsoft Azure
- **Skill Evidence Limitations:** Skill frequencies are extracted strictly from Adzuna API description snippets (external job URLs were not scraped).
- **Salary Sample Caveat:** Small compensation sample caveat (n=4 < 30); interpret quartile range cautiously.
- **Salary Selection-Bias Caveat:** Selection-bias caveat: employers that choose to disclose compensation in postings may not be representative of all hiring employers in this market.

## E. Computed Market Metrics

| Metric | Value | Definition |
| --- | ---: | --- |
| Headline API count (`Data Analyst`, `Bangalore`) | 212 | Indexed Adzuna matches returned for the initial primary query (not filtered, not summed across variants) |
| Unique deduplicated sample | 49 | Unique postings retrieved across executed query variants (50 raw - 1 duplicates) |
| Relevant analysed sample | 32 | Postings passing both pre-filter and extraction relevance checks (65.3% of deduplicated sample) |

### API Match Counts by Query Variant (Not Summed)
| Query | Location | Window (days) | Page | API Total Match Count | Returned | Retrieved At (UTC) |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Data Analyst | Bangalore | 30 | 1 | 212 | 50 | 2026-12-12T08:24:34.784877+00:00 |

- **Recency (relative to run timestamp):** 9 (28.1%) in last 7 days; 32 (100.0%) in last 30 days; median age: 10.4 days
- **Salary Statistics (INR, annual, disclosed=4, plausible sample n=4, disclosure=12.5%):** Min 600,000 | P25 (Q1) 975,000 | Median 1,350,000 | P75 (Q3) 1,687,500 | Max 1,950,000 | IQR 712,500
- **Snippet-based Technical Skill Frequencies (available Adzuna API descriptions, n=32):** SQL (4/32, 12.5%), Artificial Intelligence (2/32, 6.2%), Power BI (2/32, 6.2%), Python (2/32, 6.2%), API (1/32, 3.1%), Databricks (1/32, 3.1%), DAX (1/32, 3.1%), ERP (1/32, 3.1%), LIMS (1/32, 3.1%), Microsoft Azure (1/32, 3.1%)
- **General Competencies & Responsibilities (n=32):** Data Analysis (7/32, 21.9%), Data Modeling (4/32, 12.5%), Reporting (4/32, 12.5%), Business Insights (3/32, 9.4%), Data Quality Assurance (3/32, 9.4%), Automation (2/32, 6.2%), Business Intelligence (2/32, 6.2%), Dashboard Development (2/32, 6.2%), Data Governance (2/32, 6.2%), Data Interpretation (2/32, 6.2%)
- **Snippet Quality:** avg 500.0 chars, max 500 chars, truncated=32/32 (truncated snippets; snippet text only, no URL scraping)
- **Sample Employer Concentration (n=32, structure=fragmented):** Top 5 hold 21.9% (#1 share 6.2%, lead gap 0.0pp) — Eurofins GSC IT DC (2), Smiths Detection (2), 3M (1), Acme Services Private Limited (1), Aditi Tech Consulting Private Limited (1), ascendion (1), CertifyOS (1), Cushman & Wakefield (1), Danaher Corporation (1), eBay (1)

## F. Run Notes
- **Postings Analysed:** 32 relevant (raw: 50, deduplicated: 49)
- **Broadening Retries Used:** 0
- **Clarifying Questions & Answers:** None (request was clear)
- **Assumptions:**
  - Normalized salaries to annual INR using 2080 hrs/yr, 260 days/yr, 52 wks/yr, and 12 mos/yr.
  - Search plan approval: auto-approved / pause disabled.
  - Adzuna predicted salaries are excluded as undisclosed by policy (0 predicted encountered in relevant postings).
  - Job descriptions are truncated Adzuna snippets (avg 500.0 chars, max 500 chars); URLs were not scraped.
- **Models Used:** gemini-2.5-flash [role=main] (1 call(s), 5104 tokens), gemini-flash-lite-latest [role=fallback] (1 call(s), 6308 tokens)
- **Fallback Events:** 1
  - OutputAudit (openai/gpt-oss-20b -> gemini-flash-lite-latest): invalid_request_or_schema_rejected (OpenAIInvalidRequestError, status=400)
- **Warnings:**
  - Primary model triggered fallback for RelevanceBatch [rate_or_tpm_limit via OpenAIRateLimitError, HTTP 429].
  - Adzuna descriptions appear truncated (avg 500.0 chars, max 500 chars across 32 relevant postings; 32 hit 480..500 char ceiling); skill confidence capped at Medium and extraction reflects snippet text only.

## Data Quality & Limitations
- **Run Timestamp (UTC):** 2026-12-12T08:24:34.287786+00:00
- **Overall Brief Confidence:** Low
- **Search Date Window:** Last 30 days
- **JSON / Evidence / Markdown Consistency Verified:** True

| Pipeline Stage / Status | Count |
| --- | ---: |
| Raw fetched | 50 |
| Duplicates removed (fetch_prefilter) | 1 |
| Judged irrelevant (fetch_prefilter) | 6 |
| Sent to extraction | 43 |
| Extraction failed | 0 |
| Judged irrelevant (extraction) | 11 |
| Relevant analysed | 32 |
| Stage 1 Fetch Reconciliation (`dups + prefilter_irr + sent`) | 50 (ok=True) |
| Stage 2 Extraction Reconciliation (`failed + ext_irr + rel`) | 43 (ok=True) |
| Full Pipeline Reconciliation sum | 50 (reconciled_ok=True) |

- **Market Total vs Sample:** API reported 212 vs 49 unique sampled postings (65.3% relevant in sample). Headline market open counts are reported directly by Adzuna per search query at fetch time (persisted in run_cache/) and are not filtered for relevance or de-duplicated across title variants; they are API-reported search counts rather than sums derived from evidence.json rows.
- **Salary Sample Limitations:** Disclosed in 4 postings (12.5%), plausible sample n=4, predicted excluded=0, implausible dropped=0. Selection-bias caveat: employers that choose to disclose compensation in postings may not be representative of all hiring employers in this market.
- **Skill Extraction Limitations:** Skill frequencies are extracted strictly from Adzuna API description snippets (external job URLs were not scraped). (avg 500.0 chars, max 500 chars, truncated=True, extraction_failed=0).
- **Adzuna Coverage Limitations:** Adzuna aggregates indexed job boards in supported countries only and is not an exhaustive census of hidden/internal or unindexed openings.
- **Demand-Side Outlook Limitations:** Candidate supply, applicant counts, and actual time-to-hire are not available from Adzuna; hiring outlook is a demand-side proxy inferred solely from job postings.
