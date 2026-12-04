"""Shared loop helpers for chat agents."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from langchain_core.messages import RemoveMessage, SystemMessage
from langgraph.graph import END
from langgraph.prebuilt import ToolNode

from agent.activity import format_param, publish_activity, tool_activity


def configurable_of(config) -> dict:
    """Return the configurable dict, or an empty dict when it is missing."""
    if not isinstance(config, dict):
        return {}
    configurable = config.get("configurable") or {}
    return configurable if isinstance(configurable, dict) else {}


def latest_user_text(messages: list[Any]) -> str:
    """Return the text of the latest user message."""
    for message in reversed(messages):
        if getattr(message, "type", None) != "human":
            continue
        content = message.content
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            parts: list[str] = []
            for block in content:
                if isinstance(block, str):
                    parts.append(block)
                elif isinstance(block, dict) and block.get("type") == "text":
                    parts.append(str(block.get("text", "")))
            return "\n".join(part.strip() for part in parts if part.strip())
        return ""
    return ""


def message_text(message: Any) -> str:
    """Return the text content of one model message."""
    content = message.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "".join(parts)
    return str(content)


def stream_part(item: object) -> tuple[str, object] | None:
    """Return ``(mode, payload)`` for one multi-mode graph event."""
    if not isinstance(item, tuple):
        return None
    if len(item) == 2 and isinstance(item[0], str):
        return item[0], item[1]
    if len(item) == 3 and isinstance(item[1], str):
        return item[1], item[2]
    return None


class AgentLoop:
    """Thread id, message window, model call, and tool execution for one agent."""

    def __init__(
        self,
        *,
        default_thread_id: str = "default",
        max_messages: int = 20,
        tool_node: str = "tools",
    ) -> None:
        """Store the defaults for one agent loop."""
        self.default_thread_id = default_thread_id
        self.max_messages = max_messages
        self.tool_node = tool_node
        self.model = None
        self.model_of: Callable[[], Any] | None = None
        self.system: str | Callable[[Any, Any], str] = ""
        self.tools = None
        self.tool_defs = None

    def configure(
        self,
        *,
        model=None,
        model_of: Callable[[], Any] | None = None,
        system: str | Callable[[Any, Any], str],
        tools,
        tool_defs=None,
    ) -> AgentLoop:
        """Attach the model, prompt, and tools for this agent.

        Pass ``model`` or ``model_of``. ``model_of`` is called on every turn,
        so replacing the module-level model is visible here. ``system`` is a
        string or ``(state, config) -> str``. ``tools`` and ``tool_defs`` are
        a list or ``config -> list``. ``tool_defs`` is what the model sees;
        ``tools`` is what actually runs. When ``tool_defs`` is omitted, the
        model is bound to ``tools``. Every tool call is published as an activity.
        """
        if model is None and model_of is None:
            raise RuntimeError("pass model or model_of")
        if model is not None and model_of is not None:
            raise RuntimeError("pass model or model_of, not both")
        self.model = model
        self.model_of = model_of
        self.system = system
        self.tools = tools
        self.tool_defs = tools if tool_defs is None else tool_defs
        return self

    def _chat_model(self):
        if self.model_of is not None:
            return self.model_of()
        if self.model is None:
            raise RuntimeError("call AgentLoop.configure before call_model")
        return self.model

    def thread_id_of(self, config) -> str:
        """Return the session id, or the default thread when it is blank."""
        session_id = configurable_of(config).get("session_id")
        if session_id is None or str(session_id).strip() == "":
            return self.default_thread_id
        return str(session_id)

    def max_messages_of(self, config) -> int:
        """Return the configured window, or this loop's default when unset."""
        value = configurable_of(config).get("max_messages")
        try:
            value = int(value)
        except (TypeError, ValueError):
            return self.max_messages
        return value if value > 0 else self.max_messages

    def with_thread_id(self, config) -> dict:
        """Copy config and guarantee configurable.thread_id exists."""
        config = dict(config or {})
        configurable = dict(config.get("configurable") or {})
        if not configurable.get("thread_id"):
            configurable["thread_id"] = self.thread_id_of(config)
        config["configurable"] = configurable
        return config

    def should_continue(self, state):
        """Route to the tool node when the latest message calls a tool."""
        messages = state["messages"]
        last_message = messages[-1]
        if not last_message.tool_calls:
            return END
        return self.tool_node

    def trim_messages(self, state, config):
        """Drop messages past the window without splitting the latest user turn."""
        messages = state["messages"]
        limit = self.max_messages_of(config)
        if len(messages) <= limit:
            return {}
        safe_start = 0
        for idx in range(len(messages) - 1, -1, -1):
            if messages[idx].type == "human":
                safe_start = idx
                break
        cutoff = max(0, safe_start - (limit - (len(messages) - safe_start)))
        to_remove = messages[:cutoff]
        if not to_remove:
            return {}
        return {"messages": [RemoveMessage(id=m.id) for m in to_remove]}

    def _system_text(self, state, config) -> str:
        system = self.system
        if callable(system):
            return system(state, config)
        return system

    def _resolve(self, value, config):
        if value is None:
            return []
        if callable(value):
            return value(config)
        return value

    def _tool_calls(self, state) -> list[dict[str, Any]]:
        messages = state.get("messages") or []
        if not messages:
            return []
        calls = getattr(messages[-1], "tool_calls", None) or []
        return [call for call in calls if isinstance(call, dict)]

    async def call_model(self, state, config):
        """Call the model with the system prompt, recent history, and tools."""
        history = state["messages"][-self.max_messages_of(config):]
        messages = [SystemMessage(content=self._system_text(state, config))] + history
        model = self._chat_model()
        definitions = self._resolve(self.tool_defs, config)
        if definitions:
            model = model.bind_tools(definitions)
        response = await model.ainvoke(messages)
        return {"messages": [response]}

    async def run_tools(self, state, config, **kwargs):
        """Run every tool call and publish its name, arguments, and result."""
        if self.tools is None:
            raise RuntimeError("call AgentLoop.configure before run_tools")
        counts: dict[str, int] = {}
        tracked: dict[str, tuple[str, str]] = {}
        for call in self._tool_calls(state):
            name = str(call.get("name") or "tool")
            index = counts.get(name, 0)
            counts[name] = index + 1
            identifier = str(call.get("id") or "").strip() or f"{name}-{index}"
            param = format_param(call.get("args"))
            tracked[identifier] = (name, param)
            publish_activity(tool_activity(identifier, name, param, "running"))
        try:
            result = await ToolNode(self._resolve(self.tools, config)).ainvoke(
                state, config, **kwargs
            )
        except Exception:
            for identifier, (name, param) in tracked.items():
                publish_activity(
                    tool_activity(identifier, name, param, "error", "工具没有完成")
                )
            raise
        finished: set[str] = set()
        messages = result.get("messages") if isinstance(result, dict) else None
        for message in messages or []:
            identifier = str(getattr(message, "tool_call_id", "") or "")
            if identifier not in tracked:
                continue
            finished.add(identifier)
            name, param = tracked[identifier]
            failed = getattr(message, "status", None) == "error"
            publish_activity(
                tool_activity(
                    identifier,
                    name,
                    param,
                    "error" if failed else "complete",
                    message_text(message),
                )
            )
        for identifier, (name, param) in tracked.items():
            if identifier not in finished:
                publish_activity(
                    tool_activity(identifier, name, param, "error", "工具没有完成")
                )
        return result
