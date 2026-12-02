"""LLM client abstractions: OpenAI-compatible REST client and deterministic scripted client."""

from __future__ import annotations

import json
import os
import urllib.request
from typing import Any, Callable, Protocol


class LLMClient(Protocol):
    """Protocol for planner models returning structured next-step JSON decisions."""

    def plan_next_step(
        self,
        working_context: dict[str, Any],
        available_tools: list[str],
    ) -> dict[str, Any]:
        """Return {'action': 'tool_call'|'final_answer', ...}."""


class OpenAICompatibleClient:
    """Lightweight REST client compatible with OpenAI, OpenRouter, and Gemini endpoints."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        timeout_s: float = 30.0,
    ) -> None:
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.model = model or os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
        self.timeout_s = timeout_s
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY is required for OpenAICompatibleClient.")

    def plan_next_step(
        self,
        working_context: dict[str, Any],
        available_tools: list[str],
    ) -> dict[str, Any]:
        system_prompt = (
            "You are an enterprise decision-support planner. Respond ONLY with JSON.\n"
            f"Available tools: {available_tools}.\n"
            "Return either:\n"
            '  {"action": "tool_call", "tool_name": "<name>", "tool_args": {...}}\n'
            'or:\n'
            '  {"action": "final_answer", "answer": "<concise grounded answer>"}\n'
            "Always inspect_schema before querying an unseen table, and call "
            "request_human_approval when business definitions or actions are ambiguous."
        )
        payload = {
            "model": self.model,
            "response_format": {"type": "json_object"},
            "temperature": 0.0,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(working_context)},
            ],
        }
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        content = body["choices"][0]["message"]["content"]
        return json.loads(content)


class ScriptedPlannerClient:
    """Deterministic policy client for reproducible offline testing and benchmark replay."""

    def __init__(
        self,
        policy: Callable[[dict[str, Any], list[str]], dict[str, Any]],
    ) -> None:
        self._policy = policy

    def plan_next_step(
        self,
        working_context: dict[str, Any],
        available_tools: list[str],
    ) -> dict[str, Any]:
        return self._policy(working_context, available_tools)
