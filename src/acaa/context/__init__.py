"""Provenance-aware interaction context and executable tool-call ledger.

External context is recorded separately from model inputs and hidden states.
A record is not claimed to be represented until a runtime verifies its forward pass.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from hashlib import sha256
import json
from typing import Any, Callable, Dict, List, Mapping, Optional


@dataclass
class ContextMessage:
    sequence: int
    role: str
    content: Any
    source: str
    call_id: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ForwardRecord:
    model_id: str
    model_revision: str
    input_sha256: str
    token_ids_sha256: str
    selected_layers: List[int]
    hidden_shapes: List[List[int]]
    message_token_spans: Dict[str, List[int]]
    kv_cache_reused: bool = False


@dataclass
class AgentContext:
    task_id: str
    user_goal: str
    messages: List[ContextMessage] = field(default_factory=list)
    forwards: List[ForwardRecord] = field(default_factory=list)

    def append(
        self,
        role: str,
        content: Any,
        source: str,
        call_id: Optional[str] = None,
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> ContextMessage:
        if not role or not source:
            raise ValueError("role and source must be non-empty")
        msg = ContextMessage(
            sequence=len(self.messages),
            role=role,
            content=content,
            source=source,
            call_id=call_id,
            metadata=dict(metadata or {}),
        )
        self.messages.append(msg)
        return msg

    def append_forward(self, record: ForwardRecord) -> None:
        if len(record.input_sha256) != 64 or len(record.token_ids_sha256) != 64:
            raise ValueError("input and token ID digests must be SHA-256 hex")
        self.forwards.append(record)

    def chat_messages(self) -> List[Dict[str, Any]]:
        """Return role/content pairs for a backend-specific template adapter."""
        return [{"role": msg.role, "content": msg.content} for msg in self.messages]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "user_goal": self.user_goal,
            "messages": [asdict(msg) for msg in self.messages],
            "forwards": [asdict(record) for record in self.forwards],
        }

    def digest(self) -> str:
        payload = json.dumps(
            self.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=False
        )
        return sha256(payload.encode("utf-8")).hexdigest()


@dataclass
class ToolCall:
    call_id: str
    name: str
    arguments: Dict[str, Any]


@dataclass
class ToolResult:
    call_id: str
    name: str
    result: Any
    ok: bool


class ToolRegistry:
    """Dispatch registered functions and append their actual results to context."""

    def __init__(self) -> None:
        self._tools: Dict[str, Callable[..., Any]] = {}

    def register(self, name: str, function: Callable[..., Any]) -> None:
        if not name or name in self._tools:
            raise ValueError("tool name must be non-empty and unique")
        self._tools[name] = function

    def invoke(self, call: ToolCall, context: AgentContext) -> ToolResult:
        if call.name not in self._tools:
            raise KeyError("unknown tool: {}".format(call.name))
        context.append(
            role="assistant",
            content={"tool_call": {"name": call.name, "arguments": call.arguments}},
            source="agent",
            call_id=call.call_id,
        )
        try:
            result = self._tools[call.name](**call.arguments)
            outcome = ToolResult(call.call_id, call.name, result, True)
        except Exception as exc:
            outcome = ToolResult(
                call.call_id,
                call.name,
                {"error_type": type(exc).__name__, "error": str(exc)},
                False,
            )
        context.append(
            role="tool",
            content=outcome.result,
            source="tool:{}".format(call.name),
            call_id=call.call_id,
            metadata={"ok": outcome.ok},
        )
        return outcome
