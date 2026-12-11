# Talent Market Scout Agent

Human-in-the-loop AI agent built with **LangGraph** and **LangChain** that turns a hiring request into an evidence-backed talent market brief powered by the Adzuna Jobs API.

## Setup

1. Copy `.env.example` to `.env` and fill in your `ADZUNA_APP_ID`, `ADZUNA_APP_KEY`, and LLM provider key(s).
2. Create a virtual environment and install dependencies:
   ```bash
   python -m venv .venv
   pip install -r requirements.txt
   pip install -e .
   ```

## Running Locally

- **CLI:**
  ```bash
  python run_cli.py --request "Data Analyst, Bangalore"
  # Optional Pause 2 plan approval & persistent user memory:
  python run_cli.py --request "Engineer, Texas" --user-id parth --approve-plan
  ```
- **Streamlit Web UI:**
  ```bash
  streamlit run app/streamlit_app.py
  ```
- **Tests:**
  ```bash
  pytest -v
  ```

## Methodology & Design Justifications

### Confidence Thresholds (`confidence_for(n, consistency)`)
Confidence tags on insights are computed deterministically in Python (`src/scout/analysis/metrics.py`) from sample size `n` and data consistency (never chosen by the LLM):
- **High:** `n >= 30` relevant postings **and** consistency `>= 0.70` (e.g., tight salary IQR relative to median, high recency/skill share agreement). At `n >= 30`, medians, quartiles, and skill shares stabilize against single-posting noise.
- **Medium:** `10 <= n < 30` postings, **or** `n >= 30` with mixed consistency (`0.40 <= consistency < 0.70`). Directional evidence, but sensitive to outliers or split patterns.
- **Low:** `n < 10` postings **or** consistency `< 0.40` (thin or noisy evidence).
- **Salary Insights Sample Size:** Salary insights strictly use `n = salary_stats.sample_count` (relevant postings with disclosed, plausible, non-predicted compensation)—never total postings—and Adzuna predicted salaries are treated as undisclosed.

### Hiring Outlook Limitations (Demand-Side Proxy)
Adzuna provides **demand-side job posting data only** and exposes no direct candidate-supply, applicant-per-role, or time-to-fill telemetry. Accordingly, `HiringOutlook` (`Favourable`, `Competitive`, or `Hard to fill`) is a **demand-side proxy** informed by deterministic posting volume, top-3 employer concentration, 7-day/30-day posting freshness, pay disclosure share, and skill breadth.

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
