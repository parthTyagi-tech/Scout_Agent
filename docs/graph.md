# Talent Market Scout LangGraph Diagram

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
