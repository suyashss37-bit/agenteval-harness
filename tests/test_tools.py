"""Tests for schema-validated tool registry and read-only SQL guardrails."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agenteval.demo_data import create_enterprise_db
from agenteval.state import AgentState, ResultStore
from agenteval.tools import ToolExecutionError, build_enterprise_registry


class TestTools(unittest.TestCase):
    def setUp(self) -> None:
        self.conn = create_enterprise_db()
        self.store = ResultStore(preview_limit=2)
        self.registry = build_enterprise_registry(self.conn, self.store)
        self.state = AgentState(session_id="test_tools", goal="Verify SQL guardrails")

    def test_blocks_query_before_schema_inspection(self) -> None:
        with self.assertRaises(ToolExecutionError) as ctx:
            self.registry.invoke(
                "execute_readonly_sql",
                {"query": "SELECT name FROM customers"},
                self.state,
            )
        self.assertEqual(ctx.exception.code, "SCHEMA_NOT_INSPECTED")

    def test_blocks_mutating_sql_and_disallowed_tables(self) -> None:
        self.registry.invoke("inspect_schema", {"table_name": "customers"}, self.state)
        with self.assertRaises(ToolExecutionError) as ctx_drop:
            self.registry.invoke(
                "execute_readonly_sql",
                {"query": "DROP TABLE customers"},
                self.state,
            )
        self.assertEqual(ctx_drop.exception.code, "NON_SELECT_SQL")

        with self.assertRaises(ToolExecutionError) as ctx_tbl:
            self.registry.invoke(
                "execute_readonly_sql",
                {"query": "SELECT * FROM sqlite_master"},
                self.state,
            )
        self.assertEqual(ctx_tbl.exception.code, "DISALLOWED_TABLE")

    def test_valid_query_returns_bounded_handle(self) -> None:
        self.registry.invoke("inspect_schema", {"table_name": "customers"}, self.state)
        obs = self.registry.invoke(
            "execute_readonly_sql",
            {"query": "SELECT customer_id, name FROM customers ORDER BY customer_id"},
            self.state,
        )
        self.assertEqual(obs["row_count"], 4)
        self.assertEqual(len(obs["preview_rows"]), 2)
        full = self.registry.invoke("fetch_result_rows", {"handle_id": obs["handle_id"]}, self.state)
        self.assertEqual(full["row_count"], 4)


if __name__ == "__main__":
    unittest.main()
