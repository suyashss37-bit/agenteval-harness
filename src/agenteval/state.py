"""Typed state, pass-by-reference result handles, and step checkpointing."""

from __future__ import annotations

import copy
import json
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class ResultHandle:
    """Compact reference stored in working memory instead of raw payloads."""

    handle_id: str
    source_tool: str
    columns: list[str]
    row_count: int
    preview_rows: list[dict[str, Any]]

    def to_summary(self) -> dict[str, Any]:
        """Return a token-bounded representation safe for prompt injection."""
        return {
            "handle_id": self.handle_id,
            "source_tool": self.source_tool,
            "columns": self.columns,
            "row_count": self.row_count,
            "preview_rows": self.preview_rows,
        }


class ResultStore:
    """Out-of-band storage for large SQL or tool outputs."""

    def __init__(self, preview_limit: int = 3) -> None:
        self._preview_limit = preview_limit
        self._records: dict[str, list[dict[str, Any]]] = {}

    def put(
        self,
        source_tool: str,
        columns: list[str],
        rows: list[dict[str, Any]],
    ) -> ResultHandle:
        """Persist full rows out-of-band and return a compact handle."""
        handle_id = f"res_{uuid.uuid4().hex[:8]}"
        self._records[handle_id] = copy.deepcopy(rows)
        return ResultHandle(
            handle_id=handle_id,
            source_tool=source_tool,
            columns=list(columns),
            row_count=len(rows),
            preview_rows=copy.deepcopy(rows[: self._preview_limit]),
        )

    def get(self, handle_id: str) -> list[dict[str, Any]]:
        """Dereference a result handle to access full stored rows."""
        if handle_id not in self._records:
            raise KeyError(f"Unknown result handle: {handle_id}")
        return copy.deepcopy(self._records[handle_id])


@dataclass
class StepTrace:
    """Immutable log record of a single planner-tool-observation step."""

    step_index: int
    action: str
    tool_name: str | None = None
    tool_args: dict[str, Any] | None = None
    observation: dict[str, Any] | None = None
    error: str | None = None
    latency_ms: float = 0.0


@dataclass
class AgentState:
    """Canonical typed state separated from raw LLM conversation history."""

    session_id: str
    goal: str
    pinned_constraints: list[str] = field(default_factory=list)
    discovered_schemas: dict[str, list[str]] = field(default_factory=dict)
    result_handles: dict[str, dict[str, Any]] = field(default_factory=dict)
    tool_call_hashes: dict[str, int] = field(default_factory=dict)
    traces: list[StepTrace] = field(default_factory=list)
    compacted_history: list[str] = field(default_factory=list)
    pending_hitl: dict[str, Any] | None = None
    human_feedback: str | None = None
    final_answer: str | None = None
    status: str = "running"

    def compact_working_context(self, keep_recent: int = 4) -> dict[str, Any]:
        """Build bounded working memory preserving pinned constraints and recent steps."""
        if len(self.traces) > keep_recent:
            older = self.traces[:-keep_recent]
            for step in older[len(self.compacted_history) :]:
                summary = f"step {step.step_index}: {step.action}"
                if step.tool_name:
                    summary += f" -> {step.tool_name}"
                if step.error:
                    summary += f" [err: {step.error}]"
                self.compacted_history.append(summary)

        recent = [
            {
                "step": s.step_index,
                "action": s.action,
                "tool": s.tool_name,
                "error": s.error,
                "observation": s.observation,
            }
            for s in self.traces[-keep_recent:]
        ]
        return {
            "session_id": self.session_id,
            "goal": self.goal,
            "pinned_constraints": list(self.pinned_constraints),
            "discovered_schemas": dict(self.discovered_schemas),
            "result_handles": dict(self.result_handles),
            "compacted_history": list(self.compacted_history),
            "recent_steps": recent,
            "human_feedback": self.human_feedback,
        }

    def to_dict(self) -> dict[str, Any]:
        """Serialize state for checkpointing and trajectory replay."""
        return {
            "session_id": self.session_id,
            "goal": self.goal,
            "pinned_constraints": list(self.pinned_constraints),
            "discovered_schemas": dict(self.discovered_schemas),
            "result_handles": dict(self.result_handles),
            "tool_call_hashes": dict(self.tool_call_hashes),
            "traces": [asdict(t) for t in self.traces],
            "compacted_history": list(self.compacted_history),
            "pending_hitl": copy.deepcopy(self.pending_hitl),
            "human_feedback": self.human_feedback,
            "final_answer": self.final_answer,
            "status": self.status,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AgentState":
        """Restore AgentState from a serialized checkpoint."""
        traces = [StepTrace(**item) for item in data.get("traces", [])]
        return cls(
            session_id=data["session_id"],
            goal=data["goal"],
            pinned_constraints=list(data.get("pinned_constraints", [])),
            discovered_schemas=dict(data.get("discovered_schemas", {})),
            result_handles=dict(data.get("result_handles", {})),
            tool_call_hashes=dict(data.get("tool_call_hashes", {})),
            traces=traces,
            compacted_history=list(data.get("compacted_history", [])),
            pending_hitl=copy.deepcopy(data.get("pending_hitl")),
            human_feedback=data.get("human_feedback"),
            final_answer=data.get("final_answer"),
            status=data.get("status", "running"),
        )


class CheckpointStore:
    """In-memory or JSON-serializable checkpoint store for HITL pause/resume."""

    def __init__(self) -> None:
        self._checkpoints: dict[str, str] = {}

    def save(self, state: AgentState) -> None:
        """Persist a snapshot keyed by session_id."""
        self._checkpoints[state.session_id] = json.dumps(state.to_dict())

    def load(self, session_id: str) -> AgentState:
        """Restore the latest snapshot for a session."""
        if session_id not in self._checkpoints:
            raise KeyError(f"No checkpoint found for session '{session_id}'")
        return AgentState.from_dict(json.loads(self._checkpoints[session_id]))
