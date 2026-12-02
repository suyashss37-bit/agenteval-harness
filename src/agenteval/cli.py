"""CLI entrypoints for running AgentEval benchmarks and replaying failure traces."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .demo_data import create_enterprise_db, reference_enterprise_policy
from .harness import AgentEvalHarness, BenchmarkCase
from .llm import OpenAICompatibleClient, ScriptedPlannerClient
from .planner import AgentRunner
from .state import CheckpointStore, ResultStore
from .tools import build_enterprise_registry


def load_suite(path: Path) -> list[BenchmarkCase]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [BenchmarkCase(**item) for item in raw]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="agenteval", description="AgentEval Harness CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    bench_p = sub.add_parser("benchmark", help="Run benchmark suite against scripted or live LLM planner")
    bench_p.add_argument("--suite", type=Path, default=Path("benchmarks/enterprise_suite.json"))
    bench_p.add_argument("--live", action="store_true", help="Use OPENAI_API_KEY via OpenAICompatibleClient")
    bench_p.add_argument("--out", type=Path, default=Path("traces/latest_report.json"))

    replay_p = sub.add_parser("replay", help="Inspect a saved benchmark report or failure trajectory")
    replay_p.add_argument("report", type=Path)

    args = parser.parse_args(argv)

    if args.command == "benchmark":
        conn = create_enterprise_db()
        result_store = ResultStore(preview_limit=3)
        registry = build_enterprise_registry(conn, result_store)
        llm = OpenAICompatibleClient() if args.live else ScriptedPlannerClient(reference_enterprise_policy)
        runner = AgentRunner(llm=llm, registry=registry, checkpoints=CheckpointStore(), max_steps=8)
        harness = AgentEvalHarness(runner)
        cases = load_suite(args.suite)
        report = harness.run_suite(cases, trace_output_path=args.out)
        print(
            json.dumps(
                {
                    "total_cases": report["total_cases"],
                    "passed": report["passed"],
                    "pass_rate": report["pass_rate"],
                    "avg_steps": report["avg_steps"],
                    "failure_breakdown": report["failure_breakdown"],
                },
                indent=2,
            )
        )
        return 0 if report["passed"] == report["total_cases"] else 1

    if args.command == "replay":
        report = json.loads(args.report.read_text(encoding="utf-8"))
        for case in report.get("results", []):
            status = "PASS" if case["passed"] else f"FAIL ({case['failure_mode']})"
            print(f"[{status}] {case['case_id']} | steps={case['steps_taken']} | {case.get('reason') or 'ok'}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
