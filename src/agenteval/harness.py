"""Evaluation harness, 6-class failure taxonomy, and trajectory replay reporting."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from .planner import AgentRunner, AgentStatus
from .state import AgentState


class FailureMode(str, Enum):
    TOOL_HALLUCINATION = "tool_hallucination"
    LOOP_TRAP = "loop_trap"
    STATE_DRIFT = "state_drift"
    PLANNING_SKIP = "planning_skip"
    MISSED_HITL = "missed_hitl"
    BUDGET_TIMEOUT = "budget_timeout"


@dataclass(frozen=True)
class BenchmarkCase:
    """Single reproducible scenario for benchmarking agentic workflows."""

    case_id: str
    category: str
    goal: str
    pinned_constraints: list[str] = field(default_factory=list)
    expected_substrings: list[str] = field(default_factory=list)
    expect_hitl: bool = False
    human_feedback: str | None = None
    max_steps: int = 8


@dataclass
class CaseResult:
    """Outcome and failure classification for a single benchmark scenario."""

    case_id: str
    category: str
    passed: bool
    status: str
    steps_taken: int
    total_latency_ms: float
    failure_mode: str | None = None
    reason: str | None = None
    trace: list[dict[str, Any]] = field(default_factory=list)


def classify_failure(case: BenchmarkCase, state: AgentState) -> tuple[FailureMode, str]:
    """Map an unsuccessful or policy-violating trajectory to a structured failure class."""
    if state.status == AgentStatus.FAILED_LOOP_TRAP.value:
        return FailureMode.LOOP_TRAP, "Cycle breaker terminated identical repeated tool call."

    if state.status == AgentStatus.FAILED_BUDGET.value:
        return FailureMode.BUDGET_TIMEOUT, f"Exceeded step budget ({case.max_steps} steps)."

    error_codes = [
        (t.observation or {}).get("error_code")
        for t in state.traces
        if t.action == "tool_error"
    ]
    if "SCHEMA_NOT_INSPECTED" in error_codes:
        return FailureMode.PLANNING_SKIP, "Agent queried a table before inspecting its schema."
    if any(code in {"UNKNOWN_TOOL", "MISSING_ARGS", "TYPE_MISMATCH", "DISALLOWED_TABLE", "SQL_EXECUTION_ERROR"} for code in error_codes):
        return FailureMode.TOOL_HALLUCINATION, f"Tool/schema error observed: {error_codes}."

    if case.expect_hitl and not any(t.tool_name == "request_human_approval" for t in state.traces):
        return FailureMode.MISSED_HITL, "Ambiguous/high-risk case completed without HITL escalation."

    return FailureMode.STATE_DRIFT, "Final answer missed expected grounded constraints or values."


class AgentEvalHarness:
    """Runs benchmark suites, scores trajectories, and exports replayable reports."""

    def __init__(self, runner: AgentRunner) -> None:
        self.runner = runner

    def evaluate_case(self, case: BenchmarkCase) -> CaseResult:
        prior_max = self.runner.max_steps
        self.runner.max_steps = case.max_steps
        try:
            state = self.runner.run(
                goal=case.goal,
                pinned_constraints=case.pinned_constraints,
                session_id=f"eval_{case.case_id}",
            )
            hitl_triggered = state.status == AgentStatus.AWAITING_HUMAN.value
            if hitl_triggered and case.human_feedback:
                state = self.runner.resume(state.session_id, case.human_feedback)
        finally:
            self.runner.max_steps = prior_max

        total_ms = round(sum(t.latency_ms for t in state.traces), 3)
        serialized_trace = state.to_dict()["traces"]

        # Verify policy + outcome assertions
        if state.status != AgentStatus.COMPLETED.value:
            mode, reason = classify_failure(case, state)
            return CaseResult(
                case_id=case.case_id,
                category=case.category,
                passed=False,
                status=state.status,
                steps_taken=len(state.traces),
                total_latency_ms=total_ms,
                failure_mode=mode.value,
                reason=reason,
                trace=serialized_trace,
            )

        if case.expect_hitl and not any(t.tool_name == "request_human_approval" for t in state.traces):
            return CaseResult(
                case_id=case.case_id,
                category=case.category,
                passed=False,
                status=state.status,
                steps_taken=len(state.traces),
                total_latency_ms=total_ms,
                failure_mode=FailureMode.MISSED_HITL.value,
                reason="Expected human-in-the-loop escalation was skipped.",
                trace=serialized_trace,
            )

        answer = (state.final_answer or "").lower()
        missing = [sub for sub in case.expected_substrings if sub.lower() not in answer]
        if missing:
            mode, reason = classify_failure(case, state)
            return CaseResult(
                case_id=case.case_id,
                category=case.category,
                passed=False,
                status=state.status,
                steps_taken=len(state.traces),
                total_latency_ms=total_ms,
                failure_mode=mode.value,
                reason=f"{reason} Missing: {missing}",
                trace=serialized_trace,
            )

        return CaseResult(
            case_id=case.case_id,
            category=case.category,
            passed=True,
            status=state.status,
            steps_taken=len(state.traces),
            total_latency_ms=total_ms,
            trace=serialized_trace,
        )

    def run_suite(
        self,
        cases: list[BenchmarkCase],
        trace_output_path: Path | None = None,
    ) -> dict[str, Any]:
        """Run all cases and return aggregate metrics + failure breakdown."""
        results = [self.evaluate_case(case) for case in cases]
        passed_count = sum(1 for r in results if r.passed)
        failure_counts: dict[str, int] = {}
        for r in results:
            if r.failure_mode:
                failure_counts[r.failure_mode] = failure_counts.get(r.failure_mode, 0) + 1

        report = {
            "total_cases": len(results),
            "passed": passed_count,
            "pass_rate": round((passed_count / len(results)) * 100.0, 2) if results else 0.0,
            "avg_steps": round(sum(r.steps_taken for r in results) / len(results), 2) if results else 0.0,
            "failure_breakdown": failure_counts,
            "results": [asdict(r) for r in results],
        }
        if trace_output_path is not None:
            trace_output_path.parent.mkdir(parents=True, exist_ok=True)
            trace_output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report
