"""Tests for bounded planner loop, cycle breaker, and HITL pause/resume."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agenteval.demo_data import create_enterprise_db, reference_enterprise_policy
from agenteval.llm import ScriptedPlannerClient
from agenteval.planner import AgentRunner, AgentStatus
from agenteval.state import CheckpointStore, ResultStore
from agenteval.tools import build_enterprise_registry


class TestPlanner(unittest.TestCase):
    def test_cycle_breaker_stops_repeated_identical_calls(self) -> None:
        conn = create_enterprise_db()
        registry = build_enterprise_registry(conn, ResultStore())

        def looping_policy(ctx, tools):
            return {"action": "tool_call", "tool_name": "inspect_schema", "tool_args": {"table_name": "customers"}}

        runner = AgentRunner(
            llm=ScriptedPlannerClient(looping_policy),
            registry=registry,
            max_steps=6,
            max_identical_calls=1,
        )
        state = runner.run("Loop forever")
        self.assertEqual(state.status, AgentStatus.FAILED_LOOP_TRAP.value)
        self.assertEqual(state.traces[-1].action, "cycle_breaker_triggered")

    def test_hitl_pause_and_resume_completes_workflow(self) -> None:
        conn = create_enterprise_db()
        registry = build_enterprise_registry(conn, ResultStore())
        checkpoints = CheckpointStore()
        runner = AgentRunner(
            llm=ScriptedPlannerClient(reference_enterprise_policy),
            registry=registry,
            checkpoints=checkpoints,
            max_steps=8,
        )
        paused = runner.run("Compute Q2 2026 enterprise active revenue", session_id="hitl_1")
        self.assertEqual(paused.status, AgentStatus.AWAITING_HUMAN.value)
        self.assertIsNotNone(paused.pending_hitl)

        resumed = runner.resume("hitl_1", "Exclude refunded orders.")
        self.assertEqual(resumed.status, AgentStatus.COMPLETED.value)
        self.assertIn("100000", resumed.final_answer or "")


if __name__ == "__main__":
    unittest.main()
