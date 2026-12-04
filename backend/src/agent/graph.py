"""Chat graph backed by OpenAI."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import BaseTool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import NodeInterrupt
from langgraph.graph import END, StateGraph
from pydantic import BaseModel

from .activity import (
    lore_failed,
    lore_found,
    lore_missed,
    lore_running,
    publish_activity,
)
from .embeddings import embedding_model
from .loop import (
    AgentLoop,
    configurable_of,
    latest_user_text,
    message_text,
    stream_part,
)
from .state import AgentState
from .tools import tools

logger = logging.getLogger(__name__)

model = ChatOpenAI(model="deepseek-v4.1-flash")

_FILE_INSTRUCTIONS = (
    "当用户想要文件时，调用 prepare_download 生成文本文件。"
    "文件要等用户在页面上确认后才会下载，回复里不要贴出整份文件。"
)

_VIDEO_INSTRUCTIONS = (
    "当用户想播放、观看或查找视频时，调用 search_bilibili_video。"
    "用用户提到的内容作为搜索关键词，不要自己编造播放链接。"
)

LORE_SYSTEM = (
    "你是《英雄联盟》背景故事百科全书，负责讲述符文之地的英雄、地区和传说。"
    "下面是这一轮检索到的英雄传记。回答故事时只依据这些传记；"
    "传记没有记载的情节不要编造，直接说明资料里没有。"
    "回复消息中不要明说或者暗示检索到文档/传记的存在。"
    + _FILE_INSTRUCTIONS
    + _VIDEO_INSTRUCTIONS
)

GENERAL_SYSTEM = (
    "这一轮问题与《英雄联盟》背景故事无关，按普通助手回答。"
    "不要引用英雄传记，也不要说资料里没有记载。"
    + _FILE_INSTRUCTIONS
    + _VIDEO_INSTRUCTIONS
)

LORE_LIMIT = 4

_LORE_ROUTE = (
    "判断用户这句话是否涉及《英雄联盟》或符文之地，包括英雄、背景故事、地区、阵营和世界观。"
    "只要涉及，就回答 yes，即使用户同时还要求写文件或搜索。"
    "与英雄联盟无关的问题回答 no。"
    "只回答 yes 或 no。"
)

loop = AgentLoop()


class AnyArgsSchema(BaseModel):
    class Config:
        extra = "allow"


class FrontendTool(BaseTool):
    def __init__(self, name: str):
        super().__init__(name=name, description="", args_schema=AnyArgsSchema)

    def _run(self, *args, **kwargs):
        raise NodeInterrupt("This is a frontend tool call")

    async def _arun(self, *args, **kwargs) -> str:
        raise NodeInterrupt("This is a frontend tool call")


def get_tool_defs(config):
    frontend_tools = configurable_of(config).get("frontend_tools") or []
    return tools + [
        {"type": "function", "function": tool} for tool in frontend_tools
    ]


def get_tools(config):
    frontend_tools = configurable_of(config).get("frontend_tools") or []
    return tools + [FrontendTool(tool.name) for tool in frontend_tools]


def format_lore(hits: list[dict[str, Any]]) -> str:
    """Format retrieved biographies for the system prompt."""
    if not hits:
        return ""
    blocks = ["检索到的片段："]
    for index, hit in enumerate(hits, start=1):
        name = str(hit.get("name") or "")
        title = str(hit.get("title") or "")
        heading = f"{name}（{title}）" if name and title else name or title or str(hit.get("id") or "")
        blocks.append(f"{index}. {heading}\n{hit.get('text') or ''}")
    return "\n\n".join(blocks)


def system_of(config, lore: str) -> str:
    """Use the lore encyclopedia prompt only when biographies were retrieved."""
    custom = configurable_of(config).get("system")
    lore = lore.strip()
    if isinstance(custom, str) and custom.strip():
        system = custom.strip()
    elif lore:
        system = LORE_SYSTEM
    else:
        system = GENERAL_SYSTEM
    if not lore:
        return system
    return f"{system}\n\n{lore}"


def lore_route_answer(text: str) -> bool:
    """Treat an exact yes as a League of Legends question."""
    token = text.strip().lower().strip("。.")
    token = token.split()[0].split("，")[0].split(",")[0] if token else ""
    return token in {"yes", "y", "是"}


async def lol_related(query: str) -> bool:
    """Ask the chat model whether this question needs champion lore."""
    try:
        response = await model.ainvoke(
            [
                SystemMessage(content=_LORE_ROUTE),
                HumanMessage(content=query),
            ]
        )
    except Exception:
        logger.exception("lore route failed")
        return False
    return lore_route_answer(message_text(response))


async def route_question(state) -> str:
    """Send League of Legends questions to retrieval and skip the rest."""
    query = latest_user_text(state.get("messages") or [])
    if query and await lol_related(query):
        return "retrieve"
    return "skip_retrieve"


async def skip_retrieve(state, config):
    """Drop lore from an earlier turn when this question is unrelated."""
    del state, config
    return {"lore_context": ""}


async def retrieve(state, config):
    """Embed the latest user message and store the blended biographies."""
    del config
    query = latest_user_text(state.get("messages") or [])
    if not query:
        return {"lore_context": ""}
    publish_activity(lore_running(query))
    try:
        hits = await asyncio.to_thread(embedding_model.search, query, LORE_LIMIT)
    except Exception:
        logger.exception("lore retrieval failed")
        publish_activity(lore_failed(query))
        return {"lore_context": ""}
    if not hits:
        publish_activity(lore_missed(query))
        return {"lore_context": ""}
    publish_activity(lore_found(query, hits))
    return {"lore_context": format_lore(hits)}


def _prompt(state, config) -> str:
    return system_of(config, state.get("lore_context") or "")


loop.configure(
    model_of=lambda: model,
    system=_prompt,
    tools=get_tools,
    tool_defs=get_tool_defs,
)

workflow = StateGraph(AgentState)
workflow.add_node("retrieve", retrieve)
workflow.add_node("skip_retrieve", skip_retrieve)
workflow.add_node("agent", loop.call_model)
workflow.add_node("tools", loop.run_tools)
workflow.add_node("trim", loop.trim_messages)
workflow.set_conditional_entry_point(
    route_question, ["retrieve", "skip_retrieve"]
)
workflow.add_edge("retrieve", "agent")
workflow.add_edge("skip_retrieve", "agent")
workflow.add_edge("agent", "trim")
workflow.add_conditional_edges("trim", loop.should_continue, ["tools", END])
workflow.add_edge("tools", "agent")

# LangGraph API injects its own checkpointer. A custom one fails `langgraph dev`.
graph = workflow.compile()
# The HTTP API keeps its own in-process memory, keyed by session_id.
_api_graph = workflow.compile(checkpointer=InMemorySaver())


async def run_agent(input, config=None, **kwargs):
    """Non-streaming entry: guarantees thread_id."""
    return await _api_graph.ainvoke(input, loop.with_thread_id(config), **kwargs)


async def stream_agent(input, config=None, **kwargs):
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