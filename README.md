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
3. Run the CLI:
   ```bash
   python run_cli.py --request "Data Analyst, Bangalore"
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
