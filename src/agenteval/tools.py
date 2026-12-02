"""Schema-validated tool registry and read-only SQL guardrail layer."""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from typing import Any, Callable

from .state import AgentState, ResultStore

_FORBIDDEN_SQL_KEYWORDS = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|ATTACH|DETACH|PRAGMA|VACUUM)\b",
    re.IGNORECASE,
)
_TABLE_REF_PATTERN = re.compile(r"\b(?:FROM|JOIN)\s+([a-zA-Z_][a-zA-Z0-9_]*)", re.IGNORECASE)


class ToolExecutionError(Exception):
    """Structured tool error returned to the planner for self-correction."""

    def __init__(self, code: str, message: str, hint: str | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.hint = hint

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"error_code": self.code, "message": self.message}
        if self.hint:
            payload["hint"] = self.hint
        return payload


@dataclass(frozen=True)
class ToolSpec:
    """Declarative tool contract with required arguments and types."""

    name: str
    description: str
    required_args: dict[str, type]
    handler: Callable[[dict[str, Any], AgentState], dict[str, Any]]

    def validate(self, args: dict[str, Any]) -> None:
        if not isinstance(args, dict):
            raise ToolExecutionError("INVALID_ARGS", "Tool arguments must be a JSON object.")
        missing = [k for k in self.required_args if k not in args]
        if missing:
            raise ToolExecutionError(
                "MISSING_ARGS",
                f"Missing required arguments for {self.name}: {missing}",
            )
        for key, expected_type in self.required_args.items():
            if not isinstance(args[key], expected_type):
                raise ToolExecutionError(
                    "TYPE_MISMATCH",
                    f"Argument '{key}' must be {expected_type.__name__}.",
                )


class ToolRegistry:
    """Central registry enforcing schema contracts before invoking tools."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        self._tools[spec.name] = spec

    def list_tools(self) -> list[str]:
        return sorted(self._tools.keys())

    def invoke(self, name: str, args: dict[str, Any], state: AgentState) -> dict[str, Any]:
        if name not in self._tools:
            raise ToolExecutionError(
                "UNKNOWN_TOOL",
                f"Tool '{name}' is not registered.",
                hint=f"Available tools: {self.list_tools()}",
            )
        spec = self._tools[name]
        spec.validate(args)
        return spec.handler(args, state)


def validate_readonly_sql(
    query: str,
    allowed_tables: set[str],
    discovered_schemas: dict[str, list[str]],
    require_schema_discovery: bool = True,
) -> list[str]:
    """Enforce read-only SELECT queries, table allowlists, and schema-first gating."""
    cleaned = query.strip().rstrip(";")
    if not cleaned:
        raise ToolExecutionError("EMPTY_SQL", "SQL query cannot be empty.")
    if ";" in cleaned:
        raise ToolExecutionError("MULTI_STATEMENT", "Only single SQL statements are allowed.")
    if not re.match(r"^(SELECT|WITH)\b", cleaned, re.IGNORECASE):
        raise ToolExecutionError("NON_SELECT_SQL", "Only read-only SELECT/WITH queries are permitted.")
    if _FORBIDDEN_SQL_KEYWORDS.search(cleaned):
        raise ToolExecutionError("FORBIDDEN_KEYWORD", "Mutating or administrative SQL keywords are blocked.")

    referenced = _TABLE_REF_PATTERN.findall(cleaned)
    if not referenced:
        raise ToolExecutionError("NO_TABLE", "Query must reference an allowlisted table.")

    unknown = [t for t in referenced if t not in allowed_tables]
    if unknown:
        raise ToolExecutionError(
            "DISALLOWED_TABLE",
            f"Table(s) {unknown} are not in allowlist.",
            hint=f"Allowed tables: {sorted(allowed_tables)}",
        )

    if require_schema_discovery:
        undiscovered = [t for t in referenced if t not in discovered_schemas]
        if undiscovered:
            raise ToolExecutionError(
                "SCHEMA_NOT_INSPECTED",
                f"Schema for table(s) {undiscovered} must be inspected before querying.",
                hint="Call inspect_schema first to prevent column hallucinations.",
            )
    return referenced


def build_enterprise_registry(
    conn: sqlite3.Connection,
    result_store: ResultStore,
    allowed_tables: set[str] | None = None,
    require_schema_discovery: bool = True,
    max_rows: int = 100,
) -> ToolRegistry:
    """Build the default enterprise decision-support toolset."""
    conn.row_factory = sqlite3.Row
    tables = allowed_tables or {"customers", "orders", "support_tickets"}
    registry = ToolRegistry()

    def inspect_schema(args: dict[str, Any], state: AgentState) -> dict[str, Any]:
        table = args["table_name"]
        if table not in tables:
            raise ToolExecutionError(
                "DISALLOWED_TABLE",
                f"Unknown or disallowed table '{table}'.",
                hint=f"Allowed tables: {sorted(tables)}",
            )
        rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
        columns = [r["name"] for r in rows]
        state.discovered_schemas[table] = columns
        return {"table": table, "columns": columns}

    def execute_readonly_sql(args: dict[str, Any], state: AgentState) -> dict[str, Any]:
        query = args["query"]
        referenced = validate_readonly_sql(
            query=query,
            allowed_tables=tables,
            discovered_schemas=state.discovered_schemas,
            require_schema_discovery=require_schema_discovery,
        )
        try:
            cursor = conn.execute(query)
            fetched = [dict(row) for row in cursor.fetchmany(max_rows)]
            col_names = [desc[0] for desc in (cursor.description or [])]
        except sqlite3.OperationalError as exc:
            schema_hints = {t: state.discovered_schemas.get(t, []) for t in referenced}
            raise ToolExecutionError(
                "SQL_EXECUTION_ERROR",
                str(exc),
                hint=f"Verified columns: {schema_hints}",
            ) from exc

        handle = result_store.put("execute_readonly_sql", col_names, fetched)
        summary = handle.to_summary()
        state.result_handles[handle.handle_id] = summary
        return summary

    def fetch_result_rows(args: dict[str, Any], state: AgentState) -> dict[str, Any]:
        handle_id = args["handle_id"]
        try:
            rows = result_store.get(handle_id)
        except KeyError as exc:
            raise ToolExecutionError("UNKNOWN_HANDLE", str(exc)) from exc
        limit = min(int(args.get("limit", 10)), 25)
        return {"handle_id": handle_id, "row_count": len(rows), "rows": rows[:limit]}

    def request_human_approval(args: dict[str, Any], state: AgentState) -> dict[str, Any]:
        question = args["question"]
        state.pending_hitl = {"question": question, "reason": args.get("reason", "ambiguity")}
        state.status = "awaiting_human"
        return {"status": "awaiting_human", "question": question}

    registry.register(
        ToolSpec(
            name="inspect_schema",
            description="Inspect columns of an allowlisted enterprise table.",
            required_args={"table_name": str},
            handler=inspect_schema,
        )
    )
    registry.register(
        ToolSpec(
            name="execute_readonly_sql",
            description="Execute a read-only SELECT query and return a bounded ResultHandle.",
            required_args={"query": str},
            handler=execute_readonly_sql,
        )
    )
    registry.register(
        ToolSpec(
            name="fetch_result_rows",
            description="Inspect rows from an out-of-band ResultHandle.",
            required_args={"handle_id": str},
            handler=fetch_result_rows,
        )
    )
    registry.register(
        ToolSpec(
            name="request_human_approval",
            description="Pause execution for human-in-the-loop clarification or approval.",
            required_args={"question": str},
            handler=request_human_approval,
        )
    )
    return registry
