"""Chat graph backed by OpenAI."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.constants import START
from langgraph.graph import END, StateGraph

from agent.activity import (
    lore_failed,
    lore_found,
    lore_missed,
    lore_running,
    publish_activity,
)
from agent.embeddings import embedding_model
from agent.loop import AgentLoop, latest_user_text, stream_part
from agent.outfit.tools import tools
from agent.state import AgentState

logger = logging.getLogger(__name__)

model = ChatOpenAI(model="deepseek-v4.1-flash")


LORE_SYSTEM = (
    "请参考以下穿搭风格资料给出穿搭建议"
    "文档没有记载的情节不要编造。"
    "回复消息中不要明说或者暗示检索到文档的存在。"
)

GENERAL_SYSTEM = (
    "你是智能穿搭助手。"
    "用户询问某地天气，或需要穿搭建议时，必须先调用 get_weather 或get_weather_by_ip 获取该地实时天气，"
    "有指定地区时，需要调用通过地址获取天气的工具"
    "有ip地址时，需要调用通过ip地址获取天气的工具"
    "不要凭记忆回答天气。"
    "拿到天气后，再结合用户衣橱和穿搭资料给出穿搭推荐。"
)

LORE_LIMIT = 4


loop = AgentLoop()


def get_tools():
    return tools


def format_lore(hits: list[dict[str, Any]]) -> str:
    """Format retrieved biographies for the system prompt."""
    if not hits:
        return ""
    blocks = ["检索到的穿搭知识："]
    for index, hit in enumerate(hits, start=1):
        name = str(hit.get("name") or "")
        title = str(hit.get("title") or "")
        heading = f"{name}（{title}）" if name and title else name or title or str(hit.get("id") or "")
        blocks.append(f"{index}. {heading}\n{hit.get('text') or ''}")
    return "\n\n".join(blocks)


def _prompt(state, config) -> str:
    del state, config
    return GENERAL_SYSTEM + LORE_SYSTEM



async def retrieve(state):
    """Embed the latest user message and store the blended biographies."""
    query = latest_user_text(state.get("messages") or [])
    if not query:
        return {"lore_context": ""}
    publish_activity(lore_running(query))
    try:
        hits = await asyncio.to_thread(embedding_model.outfit_search, query, LORE_LIMIT)
    except Exception:
        logger.exception("lore retrieval failed")
        publish_activity(lore_failed(query))
        return {"lore_context": ""}
    if not hits:
        publish_activity(lore_missed(query))
        return {"lore_context": ""}
    publish_activity(lore_found(query, hits))
    return {"lore_context": format_lore(hits)}

loop.configure(
    model_of=lambda: model,
    system=_prompt,
    tools=lambda config: get_tools(),
)

workflow = StateGraph(AgentState)
workflow.add_node("retrieve", retrieve)
workflow.add_node("agent", loop.call_model)
workflow.add_node("tools", loop.run_tools)
workflow.add_node("trim", loop.trim_messages)
workflow.add_edge(START, "retrieve")
workflow.add_edge("retrieve", "agent")
workflow.add_edge("agent", "trim")
workflow.add_conditional_edges("trim", loop.should_continue, ["tools", END])
workflow.add_edge("tools", "agent")

# LangGraph API injects its own checkpointer. A custom one fails `langgraph dev`.
graph = workflow.compile()
# The HTTP API keeps its own in-process memory, keyed by session_id.
_api_graph = workflow.compile(checkpointer=InMemorySaver())


async def run_agent(input, config=None, **kwargs):
    """Non-streaming entry: guarantees thread_id."""
    return await _api_graph.ainvoke(input, config, **kwargs)


async def outfit_stream_agent(input, config=None, **kwargs):
    """Stream answer tokens and activity events for one turn."""
    kwargs.pop("stream_mode", None)
    async for item in _api_graph.astream(
        input,
        loop.with_thread_id(config),
        stream_mode=["messages", "custom"],
        **kwargs,
    ):
        part = stream_part(item)
        if part is None:
            continue
        mode, payload = part
        if mode == "custom":
            if isinstance(payload, dict) and payload.get("type") == "activity":
                yield payload
            continue
        if mode == "messages":
            yield payload