# AgentEval Harness

A lightweight, zero-dependency Python framework for **stateful enterprise agents**, **pass-by-reference long-horizon memory**, **human-in-the-loop (HITL) checkpointing**, and **trajectory-replay evaluation**.

Built by [Suyash Shinde](https://github.com/suyashss37-bit) to demonstrate production-grade agent orchestration, guardrail enforcement, and structured failure-mode benchmarking.

---

## Core Architecture

```
User Goal + Pinned Constraints
        │
        ▼
┌───────────────────────────────────────┐
│  AgentRunner (Bounded Plan-Execute)   │◄──── Step Budget & SHA-256 Cycle Breaker
│  - Typed AgentState + Compaction      │
│  - CheckpointStore (HITL Pause/Resume)│
└──────────────────┬────────────────────┘
                   │ JSON-Schema Tool Call
                   ▼
┌───────────────────────────────────────┐
│  ToolRegistry + SQL Guardrails        │
│  - Schema-first table inspection      │
│  - Read-only SELECT/WITH allowlist    │
│  - Pass-by-reference ResultHandle     │
└──────────────────┬────────────────────┘
                   │ StepTrace Logs
                   ▼
┌───────────────────────────────────────┐
│  AgentEvalHarness (Benchmark & Replay)│
│  - 6-class FailureMode taxonomy       │
│  - Deterministic trajectory replay    │
└───────────────────────────────────────┘
```

### Key Features
- **Bounded Planner & Cycle Breaker (`planner.py`):** Plan-and-execute loop with strict step budgets and canonicalized `(tool_name, args)` SHA-256 cycle detection to terminate loop traps early.
- **Pass-by-Reference State & Checkpointing (`state.py`):** Separates canonical `AgentState` from bounded working memory. Large SQL outputs are stored out-of-band in `ResultStore` behind compact `ResultHandle` references, while pinned user constraints survive compaction.
- **Schema-Validated Tools & SQL Guardrails (`tools.py`):** Enforces JSON-schema argument contracts, read-only `SELECT`/`WITH` allowlists, and mandatory `inspect_schema` gating prior to querying unseen tables.
- **Human-in-the-Loop Pause & Resume (`planner.py`):** Persists checkpoints at every step so ambiguous queries (`request_human_approval`) pause cleanly and resume deterministically once feedback arrives.
- **6-Class Failure Taxonomy (`harness.py`):** Evaluates end-to-end trajectories and classifies failures into `tool_hallucination`, `loop_trap`, `state_drift`, `planning_skip`, `missed_hitl`, and `budget_timeout`.

---

## Quickstart

Requires **Python 3.10+** (zero third-party dependencies for the core runtime and offline benchmark suite).

### 1. Run the Offline Benchmark Suite
```bash
PYTHONPATH=src python -m agenteval.cli benchmark --suite benchmarks/enterprise_suite.json --out traces/latest_report.json
```

Sample output:
```json
{
  "total_cases": 3,
  "passed": 3,
  "pass_rate": 100.0,
  "avg_steps": 4.33,
  "failure_breakdown": {}
}
```

### 2. Replay & Inspect Evaluation Trajectories
```bash
PYTHONPATH=src python -m agenteval.cli replay traces/latest_report.json
```

```text
[PASS] sla_breach_lookup | steps=4 | ok
[PASS] top_enterprise_customer | steps=4 | ok
[PASS] ambiguous_active_revenue_hitl | steps=5 | ok
```

### 3. Run with a Live LLM Endpoint (OpenAI-Compatible)
```bash
export OPENAI_API_KEY="your-key"
export OPENAI_MODEL="gpt-4o-mini"
PYTHONPATH=src python -m agenteval.cli benchmark --live --suite benchmarks/enterprise_suite.json
```

### 4. Run Tests
```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

---

## Project Structure

- `src/agenteval/state.py` — Typed `AgentState`, `ResultStore`/`ResultHandle`, working-memory compaction, and `CheckpointStore`
- `src/agenteval/tools.py` — `ToolRegistry`, `validate_readonly_sql`, and enterprise SQL/HITL tools
- `src/agenteval/planner.py` — `AgentRunner` bounded loop, cycle breaker, and HITL resume
- `src/agenteval/llm.py` — `OpenAICompatibleClient` and deterministic `ScriptedPlannerClient`
- `src/agenteval/harness.py` — `AgentEvalHarness`, `FailureMode` taxonomy, and trajectory replay reports
- `benchmarks/enterprise_suite.json` — Multi-step SQL, join aggregation, and HITL escalation benchmark suite
- `tests/` — Unit and end-to-end verification suite

## License
MIT License — Copyright (c) 2026 Suyash Shinde
