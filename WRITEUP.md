# Talent Market Scout Agent — Design Write-Up

## 1. Architecture (LangGraph StateGraph & Strict Data Grounding)

The agent is built as an explicit **LangGraph `StateGraph(AgentState)`** (`src/scout/graph.py`, diagram in [`docs/graph.md`](docs/graph.md)) separating semantic LLM reasoning from deterministic Python arithmetic:

```
input_guard ─▶ intake ─▶ check_clarity ──(ambiguous)──▶ clarify (interrupt) ─┐
                                │                                           │
                             (clear) ◀──────────────────────────────────────┘
                                ▼
                              plan ─▶ [approve_plan (optional interrupt)] ─▶ fetch (@tool) ─▶ dedupe
                                                                                ▲                 │
                                                                                └── broaden (≤2) ─┴─▶ Send(analyse_batch) ─▶ merge ─▶ write_brief ─▶ output_guard ─▶ render_and_save
```

- **State Schema (`src/scout/state.py`):** Structured `TypedDict` groups fields cleanly across lifecycle stages: input/guard (`raw_request`, `guard_verdict`), clarified intent vs retrieval scope (`original_role`, `original_location`, `original_seniority`, `initial_search_plan`, `search_plan`), HITL tracking (`clarification_rounds`, `user_answers`), fetch metrics (`all_fetched_postings`, `postings`, `market_query_details`, `retry_count`, `broadened`), parallel batch reduction (`batch_results: Annotated[list[PostingExtraction], operator.add]`), computed summary (`analysis_summary`), and verified outputs (`brief`, `output_audit`, `brief_paths`).
- **Model vs Deterministic Split:** A cheap fast model resolves country/currency, screens relevance, extracts per-posting skills/seniority/pay periods, and runs input/output guards—all via Pydantic `.with_structured_output(...)` with zero regex and no hardcoded domain lookup dictionaries. Python performs **all** counting, deduplication, linear-interpolation quartiles (Q1/median/Q3/IQR), two-stage reconciliation (`raw == duplicates + prefilter_irrelevant + sent_to_extraction`, `sent_to_extraction == failed + extraction_irrelevant + relevant`), and confidence assignment (`confidence_for(n, consistency)`).
- **Single-Source Outputs & Traceability:** `write_brief_node` uses the main LLM to write narrative fields grounded strictly in `analysis_summary`. `output_guard_node` audits claims/metric keys against `analysis_summary` (regenerating once if ungrounded), `render_and_save_node` persists `brief.json` and `evidence.json`, runs the standalone stdlib verifier (`verify_brief.py`), and renders `brief.md` strictly from the validated `MarketBrief` object.

---

## 2. Human-in-the-Loop (Interrupts, Checkpointing & Store Memory)

- **Pause 1 — Ambiguity Clarification (`clarify_node`):** `check_clarity_node` outputs a structured `ClarityDecision` (1–3 targeted questions when role or geography is underspecified, e.g. `"Engineer, Texas"`). A conditional edge routes clear requests straight to `plan_node`, skipping the pause; ambiguous requests call LangGraph's `interrupt(...)`. When the CLI or Streamlit UI resumes via `Command(resume=answers)` on the **same `thread_id`**, LangGraph reloads the `MemorySaver` checkpoint right at `clarify_node` without repeating earlier nodes. A 2-round ambiguity cap prevents infinite loops by proceeding with explicit documented assumptions.
- **Pause 2 (Optional) & Cross-Run Store Memory:** In the Streamlit UI (and `--approve-plan` CLI flag), `approve_plan_node` adds a second `interrupt()` so a CSM can inspect or edit title variants, location, or date window before hitting Adzuna. A LangGraph `InMemoryStore` keyed by `user_id` recalls currency, seniority, and work-mode defaults across separate threads.

---

## 3. Honest Failure Modes & Trade-Offs

1. **Adzuna Snippet Truncation (~500-char ceiling):** Adzuna's API truncates many descriptions at 480–500 characters and exposes no fuller text endpoint. Without scraping external URLs, skill extraction reflects snippet mentions only. We surface truncation rates in `Data Quality & Limitations` and cap skill confidence when snippets hit the ceiling or extraction is incomplete.
2. **Sparse Pay Disclosure & Selection Bias:** Disclosed, non-predicted salary data typically covers ~15–25% of Adzuna postings (`sample_count` can be `< 10` even across broadened searches). Wide spreads occur when few disclosed postings span varying company tiers; we use the Q1–Q3 interquartile range as the recommended band, display `n` alongside every figure, and warn on selection bias.
3. **Demand-Side Proxy for Hiring Outlook:** Adzuna lacks applicant volume, candidate supply, or historical time-to-fill telemetry. `HiringOutlook` (`Favourable` / `Competitive` / `Hard to fill`) is explicitly labeled as a **Provisional demand-side classification** inferred from posting volume, employer concentration, recency, and disclosure signals.
4. **Free-Tier Cheap-Model Reliability:** Structured batch schemas on small open-weight endpoints (e.g. Groq `openai/gpt-oss-20b`) occasionally hit `HTTP 400` or `LengthFinishReasonError`. Our wrapper avoids wasteful identical retries on deterministic 400/length errors, escalates directly to `FALLBACK_LLM_MODEL`, and degrades gracefully to a minimal deterministic brief if all tiers fail.
5. **Ephemeral Persistence:** `MemorySaver` and `InMemoryStore` reside in memory; server restarts lose paused threads and cross-run preferences.

---

## 4. What I Would Build Next

- **Durable Persistence (`PostgresSaver` / `AsyncPostgresStore`):** Replace in-memory checkpointing and Store so paused client workflows survive container restarts in production.
- **Supply-Side & Historical Calibration:** Connect ATS/campaign historical fill-rate telemetry (e.g., applicant-to-interview ratios and days-open benchmarks) so `HiringOutlook` incorporates true supply signals rather than demand proxies alone.
- **Live FX Rate Service & Full JD Ingestion:** Integrate dated currency conversion rates for multi-currency regional queries and sanctioned ATS job feeds to eliminate 500-character snippet truncation.
