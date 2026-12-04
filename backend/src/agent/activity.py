"""Visible steps the chat UI shows while a tool or retrieval runs."""

from __future__ import annotations

import json
import re
from typing import Any

from langgraph.config import get_stream_writer

MAX_TITLE = 200
MAX_DETAIL = 4000
ACTIVITY_NAME = "tool"
ACTIVITY_STATUSES = frozenset({"running", "complete", "error"})
_ID = re.compile(r"^[A-Za-z0-9_.:-]{1,80}$")


def clip(value: object, limit: int) -> str:
    """Trim text to ``limit`` characters."""
    text = str(value or "").strip()
    if len(text) <= limit:
        return text
    if limit <= 1:
        return text[:limit]
    return text[: limit - 1] + "…"


def one_line(value: object, limit: int) -> str:
    """Collapse whitespace and trim text for a single-line label."""
    return clip(" ".join(str(value or "").split()), limit)


def safe_id(identifier: object, fallback: str) -> str:
    """Return a stream id, or ``fallback`` when the candidate is unusable."""
    cleaned = str(identifier or "").strip()
    if _ID.fullmatch(cleaned):
        return cleaned
    return fallback


def format_param(args: object) -> str:
    """Return tool arguments as one JSON string."""
    if not isinstance(args, dict) or not args:
        return ""
    return json.dumps(args, ensure_ascii=False, default=str)


def tool_activity(
    identifier: object,
    tool: str,
    param: str,
    status: str,
    detail: str = "",
) -> dict[str, str]:
    """Build one activity event for any tool."""
    label = one_line(tool, MAX_TITLE) or ACTIVITY_NAME
    return {
        "type": "activity",
        "id": safe_id(identifier, label),
        "name": ACTIVITY_NAME,
        "status": status,
        "tool": label,
        "param": clip(param, MAX_DETAIL),
        "title": label,
        "detail": clip(detail, MAX_DETAIL),
    }


def publish_activity(event: dict[str, Any]) -> None:
    """Write one activity into the graph custom stream.

    Calls outside a streaming run are ignored.
    """
    try:
        get_stream_writer()(event)
    except Exception:
        return


def stream_activity(payload: object) -> dict[str, str] | None:
    """Return a validated activity event, or None when ``payload`` is not one."""
    if not isinstance(payload, dict) or payload.get("type") != "activity":
        return None
    status = payload.get("status")
    if payload.get("name") != ACTIVITY_NAME or status not in ACTIVITY_STATUSES:
        return None
    identifier = safe_id(payload.get("id"), "")
    if not identifier:
        return None
    return tool_activity(
        identifier,
        str(payload.get("tool") or payload.get("title") or ""),
        str(payload.get("param") or ""),
        str(status),
        str(payload.get("detail") or ""),
    )


def activity_for_history(payload: object) -> dict[str, str] | None:
    """Return an activity ready to store. A still-running step is marked unfinished."""
    event = stream_activity(payload)
    if event is None:
        return None
    if event["status"] == "running":
        event["status"] = "error"
        if not event["detail"]:
            event["detail"] = "未完成"
    return event


def lore_running(query: str) -> dict[str, str]:
    """Describe a biography search that has started."""
    return tool_activity("retrieve_lore", "retrieve_lore", query, "running")


def lore_found(query: str, hits: list[dict[str, Any]]) -> dict[str, str]:
    """Describe the biographies a search returned."""
    return tool_activity(
        "retrieve_lore",
        "retrieve_lore",
        query,
        "complete",
        _lore_detail(hits) or "检索到相关资料",
    )


def lore_missed(query: str) -> dict[str, str]:
    """Describe a biography search that found nothing."""
    return tool_activity(
        "retrieve_lore",
        "retrieve_lore",
        query,
        "complete",
        "没有检索到相关资料",
    )


def lore_failed(query: str) -> dict[str, str]:
    """Describe a biography search that failed."""
    return tool_activity(
        "retrieve_lore",
        "retrieve_lore",
        query,
        "error",
        "检索没有完成",
    )


def _hit_label(hit: dict[str, Any]) -> str:
    name = str(hit.get("name") or "").strip()
    title = str(hit.get("title") or "").strip()
    if name and title:
        return f"{name}（{title}）"
    return name or title or str(hit.get("id") or "资料")


def _lore_detail(hits: list[dict[str, Any]]) -> str:
    blocks: list[str] = []
    for hit in hits[:4]:
        excerpt = one_line(hit.get("text"), 160)
        label = _hit_label(hit)
        blocks.append(f"{label}\n{excerpt}" if excerpt else label)
    return "\n\n".join(blocks)
