"""Bounded plan-and-execute loop with cycle detection and HITL checkpoint resume."""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from enum import Enum
from typing import Any

from .llm import LLMClient
from .state import AgentState, CheckpointStore, StepTrace
from .tools import ToolExecutionError, ToolRegistry


class AgentStatus(str, Enum):
    RUNNING = "running"
    COMPLETED = "completed"
    AWAITING_HUMAN = "awaiting_human"
    FAILED_LOOP_TRAP = "failed_loop_trap"
    FAILED_BUDGET = "failed_budget"
    FAILED_PLANNER = "failed_planner"


def canonical_call_hash(tool_name: str, tool_args: dict[str, Any]) -> str:
    """Compute a deterministic hash for cycle detection on repeated tool calls."""
    payload = json.dumps({"tool": tool_name, "args": tool_args}, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


class AgentRunner:
    """Executes bounded reasoning loops over typed state and schema-checked tools."""

    def __init__(
        self,
        llm: LLMClient,
        registry: ToolRegistry,
        checkpoints: CheckpointStore | None = None,
        max_steps: int = 8,
        max_identical_calls: int = 1,
    ) -> None:
        self.llm = llm
        self.registry = registry
        self.checkpoints = checkpoints or CheckpointStore()
        self.max_steps = max_steps
        self.max_identical_calls = max_identical_calls

    def run(
        self,
        goal: str,
        pinned_constraints: list[str] | None = None,
        session_id: str | None = None,
    ) -> AgentState:
        """Start a new agent execution session."""
        state = AgentState(
            session_id=session_id or f"sess_{uuid.uuid4().hex[:8]}",
            goal=goal,
            pinned_constraints=list(pinned_constraints or []),
            status=AgentStatus.RUNNING.value,
        )
        return self._execute_loop(state)

    def resume(self, session_id: str, human_feedback: str) -> AgentState:
        """Resume a paused HITL session from its persisted checkpoint."""
        state = self.checkpoints.load(session_id)
        if state.status != AgentStatus.AWAITING_HUMAN.value:
            raise ValueError(f"Session '{session_id}' is not awaiting human input (status={state.status}).")
        state.human_feedback = human_feedback
        state.pending_hitl = None
        state.status = AgentStatus.RUNNING.value
        return self._execute_loop(state)

    def _execute_loop(self, state: AgentState) -> AgentState:
        available_tools = self.registry.list_tools()

        while len(state.traces) < self.max_steps:
            step_idx = len(state.traces) + 1
            t0 = time.perf_counter()
            working_ctx = state.compact_working_context()

            try:
                decision = self.llm.plan_next_step(working_ctx, available_tools)
            except Exception as exc:  # noqa: BLE001
                state.traces.append(
                    StepTrace(
                        step_index=step_idx,
                        action="planner_error",
                        error=str(exc),
                        latency_ms=(time.perf_counter() - t0) * 1000.0,
                    )
                )
                state.status = AgentStatus.FAILED_PLANNER.value
                self.checkpoints.save(state)
                return state

            action = decision.get("action")
            if action == "final_answer":
                state.final_answer = str(decision.get("answer", "")).strip()
                state.status = AgentStatus.COMPLETED.value
                state.traces.append(
                    StepTrace(
                        step_index=step_idx,
                        action="final_answer",
                        observation={"answer": state.final_answer},
                        latency_ms=(time.perf_counter() - t0) * 1000.0,
                    )
                )
                self.checkpoints.save(state)
                return state

            if action != "tool_call":
                state.traces.append(
                    StepTrace(
                        step_index=step_idx,
                        action="invalid_action",
                        error=f"Unsupported planner action: {action}",
                        latency_ms=(time.perf_counter() - t0) * 1000.0,
                    )
                )
                state.status = AgentStatus.FAILED_PLANNER.value
                self.checkpoints.save(state)
                return state

            tool_name = str(decision.get("tool_name", ""))
            tool_args = decision.get("tool_args", {})
            if not isinstance(tool_args, dict):
                tool_args = {}

            call_hash = canonical_call_hash(tool_name, tool_args)
            prior_count = state.tool_call_hashes.get(call_hash, 0)
            if prior_count >= self.max_identical_calls:
                state.traces.append(
                    StepTrace(
                        step_index=step_idx,
                        action="cycle_breaker_triggered",
                        tool_name=tool_name,
                        tool_args=tool_args,
                        error=f"Loop trap blocked: repeated identical call ({call_hash}).",
                        latency_ms=(time.perf_counter() - t0) * 1000.0,
                    )
                )
                state.status = AgentStatus.FAILED_LOOP_TRAP.value
                self.checkpoints.save(state)
                return state

            state.tool_call_hashes[call_hash] = prior_count + 1

            try:
                obs = self.registry.invoke(tool_name, tool_args, state)
                state.traces.append(
                    StepTrace(
                        step_index=step_idx,
                        action="tool_call",
                        tool_name=tool_name,
                        tool_args=tool_args,
                        observation=obs,
                        latency_ms=(time.perf_counter() - t0) * 1000.0,
                    )
                )
            except ToolExecutionError as exc:
                state.traces.append(
                    StepTrace(
                        step_index=step_idx,
                        action="tool_error",
                        tool_name=tool_name,
                        tool_args=tool_args,
                        observation=exc.to_dict(),
                        error=f"{exc.code}: {exc.message}",
                        latency_ms=(time.perf_counter() - t0) * 1000.0,
                    )
                )

            self.checkpoints.save(state)
            if state.status == AgentStatus.AWAITING_HUMAN.value:
                return state

        state.status = AgentStatus.FAILED_BUDGET.value
        self.checkpoints.save(state)
        return state
