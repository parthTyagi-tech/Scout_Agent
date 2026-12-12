# Talent Market Scout Agent

Human-in-the-loop AI agent built with **LangGraph** and **LangChain** that turns a hiring request into an evidence-backed talent market brief powered by the Adzuna Jobs API.

- **Design Write-up (1-Page):** [`WRITEUP.md`](WRITEUP.md)
- **LangGraph Diagram:** [`docs/graph.md`](docs/graph.md)
- **Sample Runs:** [`samples/`](samples/)

## Setup

1. Copy `.env.example` to `.env` and fill in your `ADZUNA_APP_ID`, `ADZUNA_APP_KEY`, and LLM provider key(s).
2. Create a virtual environment and install dependencies:
   ```bash
   python -m venv .venv
   pip install -r requirements.txt
   pip install -e .
   ```

## Running Locally

- **CLI (interactive HITL pause/resume):**
  ```bash
  python run_cli.py --request "Data Analyst, Bangalore"
  # Optional Pause 2 plan approval & persistent user memory:
  python run_cli.py --request "Engineer, Texas" --user-id parth --approve-plan
  ```
- **Offline Cache Replay (0 API calls):**
  ```bash
  python run_cli.py --use-cache --cache-key latest
  ```
- **Streamlit Web UI:**
  ```bash
  streamlit run app/streamlit_app.py
  ```
- **Independent Evidence Verifier (JSON vs evidence arithmetic):**
  ```bash
  python verify_brief.py outputs/<thread_id>/
  ```
- **Automated Test Suite:**
  ```bash
  pytest -v
  ```

## Architecture & State Schema

The graph (`src/scout/graph.py`) runs as a `StateGraph(AgentState)` with `MemorySaver` checkpointing (Pause 1 clarification + optional Pause 2 plan approval), `InMemoryStore` cross-run user preference memory, `@tool`-bound Adzuna fetching with at most 2 broaden retries, and LangGraph `Send` map-reduce batching (`BATCH_THRESHOLD = 200`).

Key field groups in [`src/scout/state.py`](src/scout/state.py) (every field carries a line-level docstring):
- **Input & Guard:** `raw_request`, `user_id`, `user_specified_currency`, `guard_verdict`, `rejected_reason`.
- **Intent vs Scope & Resolutions:** `original_role`, `original_location`, `original_seniority` (kept untouched across retries), `role`, `location`, `seniority`, `work_mode`, `currency`, `location_resolution`, `currency_decision`.
- **Clarification Loop (Pause 1):** `needs_clarification`, `clarifying_questions` (1–3 targeted questions), `user_answers`, `clarification_rounds` (max 2).
- **Plan & Approval (Pause 2):** `initial_search_plan` (preserves headline query), `search_plan`, `plan_approved`, `plan_edits`.
- **Fetch & Reconciliation:** `run_timestamp`, `all_fetched_postings`, `postings`, `duplicate_postings`, `raw_posting_count`, `duplicates_removed`, `relevant_posting_ids`, `prefilter_irrelevant_ids`, `prefilter_reasons`, `market_counts_by_query` (never summed), `market_total_openings`, `market_headline_query`, `market_query_details`, `raw_adzuna_responses`, `tool_calls_made`, `fetch_errors`, `retry_count`, `broadened`.
- **Batch Extraction & Deterministic Metrics:** `batch_results` (`operator.add` reducer), `extraction_failed_ids`, `salary_decisions`, `skill_canonical_map`, `skill_category_map`, `excluded_role_skills`, `analysis_summary`, `fallback_events`.
- **Brief, Audit & Exports:** `thread_id`, `brief` (single-source Pydantic `MarketBrief`), `brief_markdown`, `brief_paths`, `output_audit`, `output_audit_retries`, `assumptions`, `questions_asked_and_answers`, `postings_analysed`, `warnings`.

## Sample Runs

- [`samples/clear_data_analyst_bangalore/`](samples/clear_data_analyst_bangalore/) — Clear request (`"Data Analyst, Bangalore"`): skips Pause 1 (`questions_asked: []`), fetches and analyses live Adzuna postings, and passes `verify_brief.py`.
- [`samples/ambiguous_engineer_texas/`](samples/ambiguous_engineer_texas/) — Ambiguous request (`"Engineer, Texas"`): pauses with `interrupt()`, asks targeted clarifying questions, resumes via `Command(resume=...)` on the same `thread_id`, and passes `verify_brief.py`.

## Methodology & Design Justifications

### Confidence Thresholds (`confidence_for(n, consistency)`)
Confidence tags on insights are computed deterministically in Python (`src/scout/analysis/metrics.py`) from sample size `n` and data consistency (never chosen by the LLM):
- **High:** `n >= 30` relevant postings **and** consistency `>= 0.70` (e.g., tight salary IQR relative to median, high recency/skill share agreement). At `n >= 30`, medians, quartiles, and skill shares stabilize against single-posting noise.
- **Medium:** `10 <= n < 30` postings, **or** `n >= 30` with mixed consistency (`0.40 <= consistency < 0.70`). Directional evidence, but sensitive to outliers or split patterns.
- **Low:** `n < 10` postings **or** consistency `< 0.40` (thin or noisy evidence).
- **Salary Insights Sample Size:** Salary insights strictly use `evidence_n = salary_stats.sample_count` (relevant postings with disclosed, plausible, non-predicted compensation)—never total postings—and Adzuna predicted salaries are treated as undisclosed.

### Hiring Outlook Limitations (Demand-Side Proxy)
Adzuna provides **demand-side job posting data only** and exposes no direct candidate-supply, applicant-per-role, or time-to-fill telemetry. Accordingly, `HiringOutlook` (`Favourable`, `Competitive`, or `Hard to fill`) is explicitly labeled as a **Provisional demand-side classification** informed by deterministic posting volume, top-5 employer concentration, 7-day/30-day posting freshness, pay disclosure share, and skill breadth.

## Deploy (Streamlit Community Cloud & Hugging Face Spaces)

### Option A: Streamlit Community Cloud
1. Push this repository to GitHub (never commit `.env` or any keys).
2. In [share.streamlit.io](https://share.streamlit.io), select your repo (`main` branch) and set **Main file path** to `app/streamlit_app.py`.
3. Under **App settings -> Secrets**, add your environment variables in TOML format (matching `.env.example`):
   ```toml
   ADZUNA_APP_ID = "..."
   ADZUNA_APP_KEY = "..."
   LLM_PROVIDER = "google_genai"
   LLM_MODEL = "gemini-2.5-flash"
   CHEAP_LLM_MODEL = "..."
   FALLBACK_LLM_MODEL = "..."
   GOOGLE_API_KEY = "..."
   ```
   (`app/streamlit_app.py` reads `st.secrets` into `os.environ` automatically.)

### Option B: Hugging Face Spaces (Streamlit SDK)
1. Create a Space with the **Streamlit** SDK and set `app_file: app/streamlit_app.py` in the Space `README.md` frontmatter.
2. Add the same key/value pairs from `.env.example` under **Settings -> Variables and secrets** (as Secrets).
3. Ensure `requirements.txt` and `pyproject.toml` are in the repository root.

### Deployment Limitations
- Both `MemorySaver` (checkpointing paused threads) and `InMemoryStore` (long-term user preferences keyed by `user_id`) store state **in memory**. Server restarts or container sleep cycles clear paused threads and remembered preferences; swap in a SQLite or Postgres LangGraph checkpointer/store for durable multi-session persistence.
