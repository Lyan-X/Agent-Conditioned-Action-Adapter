"""Backend-neutral harness bridge.

A real selected agent backend must supply native responses and a native-call parser.
This abstraction does not itself constitute a working robot-use agent.
"""
from dataclasses import dataclass
from typing import Any, Dict, Optional, Protocol, Sequence

from acaa.context import AgentContext, ToolCall, ToolRegistry, ToolResult


class AgentBackend(Protocol):
    def respond(self, messages: Sequence[Dict[str, Any]], tools: Sequence[Dict[str, Any]]) -> Any:
        """Return the backend response or a parsed ToolCall."""


@dataclass
class HarnessTurn:
    assistant_response: Any
    tool_result: Optional[ToolResult] = None


class AgentHarness:
    def __init__(self, backend: AgentBackend, tools: ToolRegistry) -> None:
        self.backend = backend
        self.tools = tools

    def turn(
        self, context: AgentContext, tool_schemas: Sequence[Dict[str, Any]]
    ) -> HarnessTurn:
        response = self.backend.respond(context.chat_messages(), tool_schemas)
        if not isinstance(response, ToolCall):
            context.append(role="assistant", content=response, source="agent")
            return HarnessTurn(assistant_response=response)
        result = self.tools.invoke(response, context)
        return HarnessTurn(assistant_response=response, tool_result=result)
