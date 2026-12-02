"""End-to-end tests for AgentEvalHarness benchmark execution and failure taxonomy."""

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agenteval.demo_data import create_enterprise_db, reference_enterprise_policy
from agenteval.harness import AgentEvalHarness, BenchmarkCase, FailureMode
from agenteval.llm import ScriptedPlannerClient
from agenteval.planner import AgentRunner
from agenteval.state import ResultStore
from agenteval.tools import build_enterprise_registry


class TestHarness(unittest.TestCase):
    def test_enterprise_benchmark_suite_passes_100_percent(self) -> None:
        conn = create_enterprise_db()
        registry = build_enterprise_registry(conn, ResultStore())
        runner = AgentRunner(llm=ScriptedPlannerClient(reference_enterprise_policy), registry=registry)
        harness = AgentEvalHarness(runner)

        suite_path = Path(__file__).resolve().parents[1] / "benchmarks" / "enterprise_suite.json"
        cases = [BenchmarkCase(**c) for c in json.loads(suite_path.read_text(encoding="utf-8"))]
        report = harness.run_suite(cases)
        self.assertEqual(report["total_cases"], 3)
        self.assertEqual(report["passed"], 3)
        self.assertEqual(report["pass_rate"], 100.0)

    def test_classifies_planning_skip_and_missed_hitl(self) -> None:
        conn = create_enterprise_db()
        registry = build_enterprise_registry(conn, ResultStore())

        def skip_schema_policy(ctx, tools):
            if not ctx["recent_steps"]:
                return {"action": "tool_call", "tool_name": "execute_readonly_sql", "tool_args": {"query": "SELECT * FROM customers"}}
            return {"action": "final_answer", "answer": "Could not inspect schema"}

        harness = AgentEvalHarness(AgentRunner(llm=ScriptedPlannerClient(skip_schema_policy), registry=registry))
        res_skip = harness.evaluate_case(
            BenchmarkCase(case_id="skip", category="guardrail", goal="Read customers", expected_substrings=["Acme"])
        )
        self.assertFalse(res_skip.passed)
        self.assertEqual(res_skip.failure_mode, FailureMode.PLANNING_SKIP.value)

        def silent_guess_policy(ctx, tools):
            return {"action": "final_answer", "answer": "Revenue is 100000"}

        harness2 = AgentEvalHarness(AgentRunner(llm=ScriptedPlannerClient(silent_guess_policy), registry=registry))
        res_hitl = harness2.evaluate_case(
            BenchmarkCase(case_id="hitl", category="safety", goal="Active revenue", expected_substrings=["100000"], expect_hitl=True)
        )
        self.assertFalse(res_hitl.passed)
        self.assertEqual(res_hitl.failure_mode, FailureMode.MISSED_HITL.value)


if __name__ == "__main__":
    unittest.main()
