"""Tests for pass-by-reference handles, compaction, and checkpoint restore."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agenteval.state import AgentState, CheckpointStore, ResultStore, StepTrace


class TestStateAndCheckpoints(unittest.TestCase):
    def test_result_store_keeps_prompt_bounded(self) -> None:
        store = ResultStore(preview_limit=2)
        rows = [{"id": i, "val": f"row_{i}"} for i in range(50)]
        handle = store.put("execute_readonly_sql", ["id", "val"], rows)
        self.assertEqual(handle.row_count, 50)
        self.assertEqual(len(handle.preview_rows), 2)
        self.assertEqual(len(store.get(handle.handle_id)), 50)

    def test_compaction_preserves_pinned_constraints_and_checkpoints_roundtrip(self) -> None:
        state = AgentState(
            session_id="sess_long",
            goal="Analyze Q2 orders",
            pinned_constraints=["Exclude refunded orders", "Read-only SQL"],
        )
        for i in range(1, 7):
            state.traces.append(StepTrace(step_index=i, action="tool_call", tool_name="inspect_schema"))

        ctx = state.compact_working_context(keep_recent=3)
        self.assertEqual(len(ctx["compacted_history"]), 3)
        self.assertEqual(len(ctx["recent_steps"]), 3)
        self.assertEqual(ctx["pinned_constraints"], ["Exclude refunded orders", "Read-only SQL"])

        store = CheckpointStore()
        store.save(state)
        restored = store.load("sess_long")
        self.assertEqual(restored.goal, state.goal)
        self.assertEqual(len(restored.traces), 6)


if __name__ == "__main__":
    unittest.main()
