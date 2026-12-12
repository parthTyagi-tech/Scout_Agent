# Talent Market Scout Agent — LangGraph Architecture

This document shows the full **`StateGraph(AgentState)`** compiled in [`src/scout/graph.py`](../src/scout/graph.py) with a `MemorySaver` checkpointer (resuming paused threads on `thread_id`) and an `InMemoryStore` (recalling user preferences across runs).

> **Tip (VS Code / Cursor):** Press `Ctrl+Shift+V` (or click the **Open Preview to the Side** icon) while viewing this file to render the graph image ([`graph.png`](graph.png)) and tables cleanly.

---

## 1. Rendered Graph Image (`draw_mermaid_png()`)

![Talent Market Scout LangGraph StateGraph](graph.png)

*(Generated directly from the compiled LangGraph via `build_graph(require_plan_approval=True).get_graph().draw_mermaid_png()`.)*

---

## 2. Interactive Mermaid Flow Diagram (Annotated)

```mermaid
flowchart TD
    Start(["Start: Raw Hiring Request"]) --> Guard["input_guard_node (Cheap LLM Guard)"]

    Guard -->|"Valid hiring request"| Intake["intake_node (Parse Request + Recall Store)"]
    Guard -->|"Invalid / prompt injection"| EndRejected(["END: Polite Rejection"])

    Intake --> CheckClarity{"check_clarity_node: Request Clear?"}

    CheckClarity -->|"No: ambiguous (1-3 questions)"| Clarify["clarify_node: PAUSE 1 interrupt()"]
    Clarify -->|"Command(resume=answers) -> Re-check (max 2 rounds)"| CheckClarity
    Clarify -->|"Answer fails input guard"| EndRejected

    CheckClarity -->|"Yes (or max 2 rounds reached with assumptions)"| Plan["plan_node (Location + Currency + SearchPlan)"]

    Plan -->|"Pause 2 enabled (UI / --approve-plan)"| ApprovePlan["approve_plan_node: PAUSE 2 interrupt()"]
    Plan -->|"Pause 2 disabled (default CLI / tests)"| Fetch

    ApprovePlan -->|"Approved / Edits applied"| Fetch["fetch_node (@tool search_jobs via Adzuna API)"]
    ApprovePlan -->|"Rejected / Unsafe edit"| EndRejected

    Fetch --> Dedupe["dedupe_node (Deduplicate + Cheap-LLM Relevance Screen)"]

    Dedupe --> EnoughCheck{"Enough relevant postings? (target >= 30)"}
    EnoughCheck -->|"Too few AND retry_count < 2"| Broaden["broaden_node (Widen titles, dates, or geography)"]
    Broaden -->|"Fetch again (max 2 retries)"| Fetch

    EnoughCheck -->|"Enough OR retries exhausted (warn)"| AnalyseFanout["LangGraph Send API: analyse_batch (Batched <= 200 or Parallel > 200)"]

    AnalyseFanout -->|"operator.add reducer"| Merge["merge_analysis_node (Skills Canonicalisation + Salary + Python Metrics)"]
    Merge --> WriteBrief["write_brief_node (Main LLM: MarketBriefDraft)"]
    WriteBrief --> OutputGuard{"output_guard_node: Numbers & Schema Audit"}

    OutputGuard -->|"Fails first audit (retry <= 1)"| WriteBrief
    OutputGuard -->|"Passes (or drops ungrounded insight after 1 retry)"| RenderSave["render_and_save_node (Save brief.json, evidence.json, verify_brief, brief.md + Update Store)"]
    RenderSave --> EndDone(["END: Client-Ready Brief"])

    classDef pause fill:#FEF3C7,stroke:#D97706,color:#78350F,stroke-width:2px;
    classDef decision fill:#DBEAFE,stroke:#2563EB,color:#1E3A8A,stroke-width:2px;
    classDef mainllm fill:#EDE9FE,stroke:#7C3AED,color:#4C1D95,stroke-width:2px;
    classDef terminal fill:#D1FAE5,stroke:#059669,color:#065F46,stroke-width:2px;
    classDef guard fill:#F1F5F9,stroke:#475569,color:#0F172A;

    class Clarify,ApprovePlan pause;
    class CheckClarity,EnoughCheck,OutputGuard decision;
    class WriteBrief mainllm;
    class EndDone terminal;
    class Guard,EndRejected guard;
```

---

## 3. Node & Routing Breakdown

| Stage | Node | Execution Type | Purpose & Routing |
|---|---|---|---|
| **Entry Guard** | `input_guard_node` | Cheap LLM (`GuardVerdict`) | Screens empty, gibberish, off-topic, or prompt-injection inputs; routes unsafe requests cleanly to `END`. |
| **Intake** | `intake_node` | Cheap LLM (`ParsedRequest`) + `Store` | Extracts role, location, seniority, work mode, and currency; recalls saved defaults from `InMemoryStore`. |
| **Clarity Gate** | `check_clarity_node` | Cheap LLM (`ClarityDecision`) | **Conditional Edge #1:** if clear (or `clarification_rounds >= 2` with assumptions), goes to `plan_node`; else routes to `clarify_node`. |
| **Pause 1 (HITL)** | `clarify_node` | `interrupt()` + `Command(resume=...)` | Pauses with 1–3 targeted questions, re-screens resumed answer through the input guard, records Q&A, and re-parses intent before looping back to `check_clarity_node`. |
| **Search Planning** | `plan_node` | Cheap LLM (`LocationResolution`, `CurrencyDecision`, `SearchPlan`) | Resolves Adzuna country & local currency, creates `SearchPlan`, and preserves `initial_search_plan` & original intent untouched. |
| **Pause 2 (Optional)** | `approve_plan_node` | `interrupt()` + `Command(resume=...)` | Active in Streamlit UI and `--approve-plan`; lets the user approve or edit `SearchPlan` before hitting Adzuna. |
| **API Tool Fetch** | `fetch_node` | Cheap LLM (`bind_tools([search_jobs])`) | Model selects query arguments and executes `search_jobs`; preserves headline API count on initial primary query and enforces broadened scope on retries. |
| **Dedupe & Filter** | `dedupe_node` | Python + Cheap LLM (`RelevanceBatch`) | Deduplicates by ID + normalized key, screens snippet relevance, and routes via **Conditional Edge #2**: if `< 30` relevant and `retry_count < 2`, goes to `broaden_node`; otherwise fans out `Send("analyse_batch", ...)`. |
| **Broaden Loop** | `broaden_node` | Cheap LLM (`BroadenDecision`) | Runs up to `MAX_BROADEN_RETRIES = 2`: Retry 1 expands date window/titles; Retry 2 expands geography/exclusions without overwriting `original_location`. |
| **Map Extraction** | `analyse_batch` | Cheap LLM (`BatchAnalysis`) via `Send` | Extracts relevance, technical vs. general skills, seniority, and pay snippets per posting; merges into `batch_results` via `operator.add`. |
| **Deterministic Reduce** | `merge_analysis_node` | Cheap LLM (aliases/pay periods) + Python | Canonicalizes distinct raw skills, classifies pay periods, and computes all counts, Q1/median/Q3/IQR, confidence rules, and dual-stage reconciliation in Python. |
| **Brief Generation** | `write_brief_node` | Main LLM (`MarketBriefDraft`) | Writes narrative summary, insights, recommendations, and demand-side outlook grounded strictly in computed `analysis_summary`. |
| **Output Guard** | `output_guard_node` | Python + Cheap LLM (`OutputAudit`) | Verifies numbers, `metric_key`s, IQR band, outlook signals, and `posting_ids`. Regenerates once on failure; drops unsupported insights if still failing. |
| **Export & Verify** | `render_and_save_node` | Python + `verify_brief` + `Store` | Writes `brief.json` and `evidence.json`, runs stdlib arithmetic verification, renders single-source Sections A–G `brief.md`, and saves user preferences to `Store`. |

---

## 4. Raw LangGraph Auto-Generated Mermaid (`graph.get_graph().draw_mermaid()`)

<details>
<summary>Expand exact LangGraph compiled graph Mermaid output</summary>

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	input_guard_node(input_guard_node)
	intake_node(intake_node)
	check_clarity_node(check_clarity_node)
	clarify_node(clarify_node)
	plan_node(plan_node)
	approve_plan_node(approve_plan_node)
	fetch_node(fetch_node)
	dedupe_node(dedupe_node)
	broaden_node(broaden_node)
	analyse_batch(analyse_batch)
	merge_analysis_node(merge_analysis_node)
	write_brief_node(write_brief_node)
	output_guard_node(output_guard_node)
	render_and_save_node(render_and_save_node)
	__end__([<p>__end__</p>]):::last
	__start__ --> input_guard_node;
	analyse_batch --> merge_analysis_node;
	approve_plan_node -. &nbsp;end&nbsp; .-> __end__;
	approve_plan_node -.-> fetch_node;
	broaden_node --> fetch_node;
	check_clarity_node -.-> clarify_node;
	check_clarity_node -.-> plan_node;
	clarify_node -. &nbsp;end&nbsp; .-> __end__;
	clarify_node -.-> check_clarity_node;
	dedupe_node -.-> analyse_batch;
	dedupe_node -.-> broaden_node;
	fetch_node --> dedupe_node;
	input_guard_node -. &nbsp;end&nbsp; .-> __end__;
	input_guard_node -.-> intake_node;
	intake_node --> check_clarity_node;
	merge_analysis_node --> write_brief_node;
	output_guard_node -.-> render_and_save_node;
	output_guard_node -.-> write_brief_node;
	plan_node -.-> approve_plan_node;
	plan_node -.-> fetch_node;
	write_brief_node --> output_guard_node;
	render_and_save_node --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

</details>
