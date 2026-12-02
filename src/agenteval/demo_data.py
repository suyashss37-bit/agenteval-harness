"""Seeded enterprise SQLite database and deterministic reference policy for demos."""

from __future__ import annotations

import sqlite3
from typing import Any


def create_enterprise_db() -> sqlite3.Connection:
    """Create an in-memory SQLite database modeling enterprise customers, orders, and tickets."""
    conn = sqlite3.connect(":memory:")
    conn.executescript(
        """
        CREATE TABLE customers (
            customer_id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            tier TEXT NOT NULL,
            region TEXT NOT NULL
        );

        CREATE TABLE orders (
            order_id INTEGER PRIMARY KEY,
            customer_id INTEGER NOT NULL,
            amount_usd REAL NOT NULL,
            status TEXT NOT NULL,
            quarter TEXT NOT NULL,
            FOREIGN KEY (customer_id) REFERENCES customers(customer_id)
        );

        CREATE TABLE support_tickets (
            ticket_id INTEGER PRIMARY KEY,
            customer_id INTEGER NOT NULL,
            severity TEXT NOT NULL,
            sla_breached INTEGER NOT NULL,
            FOREIGN KEY (customer_id) REFERENCES customers(customer_id)
        );

        INSERT INTO customers VALUES
            (1, 'Acme Corp', 'Enterprise', 'NA'),
            (2, 'Vertex Labs', 'Enterprise', 'EU'),
            (3, 'Nova Retail', 'Growth', 'APAC'),
            (4, 'Helios Health', 'Enterprise', 'NA');

        INSERT INTO orders VALUES
            (101, 1, 42000.0, 'completed', '2026-Q2'),
            (102, 2, 58000.0, 'completed', '2026-Q2'),
            (103, 3, 12000.0, 'completed', '2026-Q2'),
            (104, 4, 31000.0, 'refunded', '2026-Q2'),
            (105, 1, 19000.0, 'completed', '2026-Q3');

        INSERT INTO support_tickets VALUES
            (501, 1, 'P1', 0),
            (502, 2, 'P1', 1),
            (503, 4, 'P2', 1),
            (504, 3, 'P3', 0);
        """
    )
    return conn


def reference_enterprise_policy(ctx: dict[str, Any], available_tools: list[str]) -> dict[str, Any]:
    """Deterministic schema-first planner policy for reproducible offline benchmarks."""
    goal = ctx["goal"].lower()
    schemas = ctx["discovered_schemas"]
    handles = ctx["result_handles"]
    feedback = ctx.get("human_feedback")

    # Handle ambiguous metric definition via HITL before executing SQL
    if "active revenue" in goal and not feedback:
        return {
            "action": "tool_call",
            "tool_name": "request_human_approval",
            "tool_args": {
                "question": "Should 'active revenue' exclude refunded orders?",
                "reason": "ambiguous_metric_definition",
            },
        }

    # Inspect required schemas first (prevents PLANNING_SKIP / TOOL_HALLUCINATION)
    for table in ("customers", "orders", "support_tickets"):
        needs_table = (
            table in goal
            or ("customer" in goal and table == "customers")
            or ("revenue" in goal and table in ("customers", "orders"))
            or ("sla" in goal and table in ("customers", "support_tickets"))
        )
        if needs_table and table not in schemas:
            return {
                "action": "tool_call",
                "tool_name": "inspect_schema",
                "tool_args": {"table_name": table},
            }

    if not handles:
        if "sla" in goal:
            return {
                "action": "tool_call",
                "tool_name": "execute_readonly_sql",
                "tool_args": {
                    "query": (
                        "SELECT c.name, t.severity FROM customers c "
                        "JOIN support_tickets t ON c.customer_id = t.customer_id "
                        "WHERE t.sla_breached = 1 ORDER BY c.name"
                    )
                },
            }
        if "active revenue" in goal:
            return {
                "action": "tool_call",
                "tool_name": "execute_readonly_sql",
                "tool_args": {
                    "query": (
                        "SELECT ROUND(SUM(o.amount_usd), 2) AS net_revenue "
                        "FROM orders o JOIN customers c ON o.customer_id = c.customer_id "
                        "WHERE c.tier = 'Enterprise' AND o.status = 'completed' AND o.quarter = '2026-Q2'"
                    )
                },
            }
        if "top enterprise customer" in goal:
            return {
                "action": "tool_call",
                "tool_name": "execute_readonly_sql",
                "tool_args": {
                    "query": (
                        "SELECT c.name, SUM(o.amount_usd) AS total_spend "
                        "FROM customers c JOIN orders o ON c.customer_id = o.customer_id "
                        "WHERE c.tier = 'Enterprise' AND o.status = 'completed' "
                        "GROUP BY c.name ORDER BY total_spend DESC LIMIT 1"
                    )
                },
            }

    # Synthesize grounded final answer from compact ResultHandle summaries
    latest_handle = list(handles.values())[-1] if handles else {}
    return {
        "action": "final_answer",
        "answer": f"Grounded result ({latest_handle.get('handle_id')}): {latest_handle.get('preview_rows')}",
    }
