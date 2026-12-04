import asyncio
import logging
import re
from typing import Any

import json
from langchain_core.messages import HumanMessage, RemoveMessage, SystemMessage, ToolMessage, AIMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.constants import START
from langgraph.graph import END, StateGraph
from langgraph.prebuilt import ToolNode

from agent import db
from agent.loop import AgentLoop
from agent.state import AgentState

logger = logging.getLogger(__name__)
model = ChatOpenAI(model="deepseek-v4.1-flash")
TOOL_RETRY_MAX= 5
MAX_ROWS=100

ALLOWED_TABLES = frozenset({
    "artist", "album", "track", "genre", "media_type",
    "playlist", "playlist_track", "customer", "employee",
    "invoice", "invoice_line",
})

_TABLE_RE = re.compile(
    r"\b(?:from|join)\s+([a-zA-Z_][\w.]*)",
    re.IGNORECASE,
)

_WRITE_KEYWORDS = (
    "insert", "update", "delete", "drop", "alter", "truncate",
    "create", "grant", "revoke", "merge", "call", "exec",
    "copy", "vacuum", "comment", "lock",
)

CHINOOK_SCHEMA = """
表结构（PostgreSQL，所有表名和字段名均为小写）：

artist(artist_id PK, name)
album(album_id PK, title, artist_id FK->artist)
track(track_id PK, name, album_id FK->album, media_type_id FK->media_type,
      genre_id FK->genre, composer, milliseconds, bytes, unit_price)
genre(genre_id PK, name)
media_type(media_type_id PK, name)
playlist(playlist_id PK, name)
playlist_track(playlist_id FK->playlist, track_id FK->track, PK(playlist_id, track_id))
customer(customer_id PK, first_name, last_name, company, address, city, state,
         country, postal_code, phone, fax, email, support_rep_id FK->employee)
employee(employee_id PK, last_name, first_name, title, reports_to FK->employee,
         birth_date, hire_date, address, city, state, country, postal_code, phone, fax, email)
invoice(invoice_id PK, customer_id FK->customer, invoice_date, billing_address,
        billing_city, billing_state, billing_country, billing_postal_code, total)
invoice_line(invoice_line_id PK, invoice_id FK->invoice, track_id FK->track,
             unit_price, quantity)

常用关联：
- 客户购买记录：invoice.customer_id = customer.customer_id，
  invoice.invoice_id = invoice_line.invoice_id，
  invoice_line.track_id = track.track_id
- 曲目所属专辑/艺人：track.album_id = album.album_id，album.artist_id = artist.artist_id
- 曲风/媒体类型：track.genre_id = genre.genre_id，track.media_type_id = media_type.media_type_id
- 播放列表：playlist_track.playlist_id = playlist.playlist_id，
  playlist_track.track_id = track.track_id
"""


SQL_EXAMPLES = """
示例：

-- 例 1：聚合 + 排序 + 分页（销量最高的前 5 位艺人）
SELECT ar.name AS artist_name, SUM(il.quantity) AS total_sold
FROM invoice_line il
JOIN track t ON il.track_id = t.track_id
JOIN album al ON t.album_id = al.album_id
JOIN artist ar ON al.artist_id = ar.artist_id
GROUP BY ar.name
ORDER BY total_sold DESC
LIMIT 5;

-- 例 2：日期过滤 + JOIN（2009 年来自巴西的客户买了哪些曲目）
SELECT c.first_name, c.last_name, t.name AS track_name, i.invoice_date
FROM invoice i
JOIN customer c ON i.customer_id = c.customer_id
JOIN invoice_line il ON i.invoice_id = il.invoice_id
JOIN track t ON il.track_id = t.track_id
WHERE c.country = 'Brazil'
  AND i.invoice_date >= '2009-01-01'
  AND i.invoice_date < '2010-01-01'
ORDER BY i.invoice_date;

-- 例 3：子查询 / 聚合比较（消费总额高于平均值的客户）
SELECT c.first_name, c.last_name, SUM(i.total) AS total_spent
FROM customer c
JOIN invoice i ON c.customer_id = i.customer_id
GROUP BY c.customer_id, c.first_name, c.last_name
HAVING SUM(i.total) > (
    SELECT AVG(customer_total)
    FROM (
        SELECT SUM(total) AS customer_total
        FROM invoice
        GROUP BY customer_id
    ) sub
)
ORDER BY total_spent DESC;
"""

GENERAL_SYSTEM = (
    "你是自然语言转 SQL 的智能助手。用户输入的自然语言是对 Chinook 数据库的查询需求。"
    "你需要根据用户需求，结合下面的表结构和字段信息，生成一条 PostgreSQL 的 SELECT 语句，"
    "并调用 sql_query 工具执行它。\n\n"
    "规则：\n"
    "1. 只生成只读的 SELECT 或 WITH 查询，禁止 INSERT/UPDATE/DELETE/DROP/ALTER/TRUNCATE。\n"
    "2. 表名、字段名一律小写，字符串用单引号，标识符需要时用双引号。\n"
    "3. 聚合查询要给别名；排序用 ORDER BY；分页用 LIMIT。\n"
    "4. 日期字段是 TIMESTAMP，比较时用 DATE 或 TIMESTAMP 字面量（如 '2009-01-01'）。\n"
    "5. 如果用户需求模糊（比如没说时间范围、没说排序），先按最常见的理解生成，不要反问。\n"
    "6. 如果 sql_query 返回 error，阅读错误信息修正 SQL 后重试，不要重复提交同样的错误 SQL。\n"
    "7. 拿到查询结果后，用自然语言向用户解释结果，不要直接甩 JSON。\n\n"
    "8. 无论内部推理还是最终回答，始终使用中文。工具返回的英文错误信息也要用中文向用户解释。\n"
    f"{SQL_EXAMPLES}\n"
    f"数据库表结构：\n{CHINOOK_SCHEMA}"
)


class SqlCheckResult:
    message: str
    passed: bool

    def __init__(self, message: str, passed: bool):
        self.message = message
        self.passed = passed

    def __repr__(self):
        return f"SqlCheckResult(message={self.message!r}, passed={self.passed})"


def _prompt(state, config) -> str:
    return GENERAL_SYSTEM

def sql_query(sql: str) -> str:
    """Execute a read-only SQL query against the Chinook database."""
    logger.info("Trying to execute SQL query: %s", sql)
    if not sql or not sql.strip():
        raise ValueError("SQL 为空，请生成一条 SELECT 语句。")

    stripped = sql.strip().lstrip("(").lower()
    if not stripped.startswith("select") and not stripped.startswith("with"):
        raise ValueError("只允许执行 SELECT / WITH 查询，禁止写操作。")

    try:
        with db.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql)
                columns = [d[0] for d in cur.description] if cur.description else []
                rows = cur.fetchmany(MAX_ROWS + 1)
                truncated = len(rows) > MAX_ROWS
                if truncated:
                    rows = rows[:MAX_ROWS]
    except Exception as e:
        return f"SQL 执行失败: {type(e).__name__}: {e}"

    if not columns:
        return json.dumps(
            {"error": "查询执行成功，但没有返回任何列。"},
            ensure_ascii=False,
        )

    if not rows:
        return json.dumps(
            {"columns": columns, "rows": [], "row_count": 0,
             "message": "查询成功，但没有匹配的数据行。"},
            ensure_ascii=False,
        )

    # row 可能是 dict（DictCursor）或元组（普通游标），统一转成 dict
    data = []
    for row in rows:
        if hasattr(row, "keys"):
            data.append({c: row.get(c) for c in columns})
        else:
            data.append(dict(zip(columns, row)))

    payload = {
        "columns": columns,
        "row_count": len(data),
        "rows": data,
    }
    if truncated:
        payload["truncated"] = True
        payload["message"] = f"结果超过 {MAX_ROWS} 行，仅返回前 {MAX_ROWS} 行。"

    logger.info("sql_query 返回 %s 行数据", data)
    return json.dumps(payload, ensure_ascii=False, default=str)

def get_tools():
    return [sql_query]

def guard_node(state: AgentState):
    last_message = state["messages"][-1]
    if not getattr(last_message, "tool_calls", None):
        return {}

    current = state.get("sql_retry_count", 0)

    for tc in last_message.tool_calls:
        sql = tc["args"].get("sql")
        if not sql:
            return {
                "messages": [ToolMessage(content="缺少 sql 参数，请重新生成。", tool_call_id=tc["id"])],
                "sql_retry_count": current + 1,   # 显式 +1
            }
        result = sql_safe(sql)
        if not result.passed:
            return {
                "messages": [ToolMessage(content=result.message, tool_call_id=tc["id"])],
                "sql_retry_count": current + 1,   # 显式 +1
            }

    # 全部通过 → 归零
    return {"sql_retry_count": 0}



def sql_safe(sql: str) -> SqlCheckResult:
    if not sql or not sql.strip():
        return SqlCheckResult(message="SQL 为空。", passed=False)

    normalized = sql.strip().lower()

    # 1. 必须是以 select / with 开头（with 允许 CTE）
    if not (normalized.startswith("select") or normalized.startswith("with")):
        return SqlCheckResult(
            message="只允许 SELECT 或 WITH 查询，禁止写操作。",
            passed=False,
        )

    # 2. 禁止多语句（分号后还有非空内容）
    #    去掉末尾分号和空白后，如果中间还有分号，说明是多语句
    body = normalized.rstrip().rstrip(";")
    if ";" in body:
        return SqlCheckResult(
            message="禁止一次执行多条 SQL 语句。",
            passed=False,
        )

    # 3. 禁止写关键字出现在语句里（防止 WITH ... DELETE 这类 CTE 写操作）
    for kw in _WRITE_KEYWORDS:
        if re.search(rf"\b{kw}\b", body):
            return SqlCheckResult(
                message=f"检测到非只读关键字：{kw.upper()}，只允许 SELECT。",
                passed=False,
            )

    # 4. 提取所有引用的表，校验是否存在
    tables = {m.group(1).lower() for m in _TABLE_RE.finditer(body)}
    # 去掉 schema 前缀，如 public.album -> album
    tables = {t.split(".")[-1] for t in tables}

    unknown = tables - ALLOWED_TABLES
    if unknown:
        return SqlCheckResult(
            message=f"引用了不存在的表：{', '.join(sorted(unknown))}。"
                    f"可用的表：{', '.join(sorted(ALLOWED_TABLES))}。",
            passed=False,
        )

    if not tables:
        # 纯 SELECT 1 这种没有 FROM 的查询，允许
        return SqlCheckResult(message="SQL 安全检查通过（无表引用）。", passed=True)

    return SqlCheckResult(message="SQL 安全检查通过。", passed=True)


def safe_tool(state: AgentState) -> str:
    last_message = state["messages"][-1]
    if isinstance(last_message, ToolMessage):
        if state.get("sql_retry_count", 0) >= TOOL_RETRY_MAX:
            return END
        return "agent"
    if not getattr(last_message, "tool_calls", None):
        return END
    return "tools"

def should_continue(state: AgentState):
    """Guard to ensure the agent is in a valid state."""
    messages = state["messages"]
    last_message = messages[-1]
    if not last_message.tool_calls:
        return END
    return "guard"


loop = AgentLoop()

loop.configure(
    model_of=lambda: model,
    system=_prompt,
    tools=lambda config: get_tools(),
)

workflow = StateGraph(AgentState)

workflow.add_node("agent", loop.call_model)
workflow.add_node("tools", loop.run_tools)
workflow.add_node("trim", loop.trim_messages)
workflow.add_node("guard", guard_node)

workflow.add_edge(START, "agent")
workflow.add_edge("agent", "trim")
workflow.add_conditional_edges("trim", should_continue, ["guard", END])
workflow.add_conditional_edges("guard", safe_tool, ["tools", "agent", END])
workflow.add_edge("tools", "agent")


# LangGraph API injects its own checkpointer. A custom one fails `langgraph dev`.
graph = workflow.compile()
# The HTTP API keeps its own in-process memory, keyed by session_id.
_api_graph = workflow.compile(checkpointer=InMemorySaver())


async def run_agent(input, config=None, **kwargs):
    """Non-streaming entry: guarantees thread_id."""
    return await _api_graph.ainvoke(input, config, **kwargs)


@tool(
    "query_chinook_db",
    description=(
            "当用户想查询 Chinook 音乐数据库（艺人、专辑、曲目、客户、发票、播放列表等）时调用。"
            "参数 query 传用户对数据的自然语言需求，例如“销量最高的前 5 位艺人”"
            "或“2009 年来自巴西的客户买了哪些曲目”。"
            "工具内部会生成 SQL、做安全校验并执行，返回自然语言形式的结果。"
            "不要自己写 SQL，直接把用户需求原样传入即可。"
    ),
)
async def query_chinook_db(
        query: str,
        config: RunnableConfig,
) -> str:
    """查询 Chinook 数据库，返回自然语言结果。

    Args:
        query: 用户对 Chinook 数据的自然语言查询需求。
    """
    thread_id = config.get("configurable", {}).get("thread_id", "sql-agent-default")
    result = await _api_graph.ainvoke(
        {"messages": [HumanMessage(content=query)]},
        {"configurable": {"thread_id": thread_id}},
    )

    # 取最后一条 AIMessage 的文本内容
    for msg in reversed(result["messages"]):
        if isinstance(msg, AIMessage) and msg.content:
            return msg.content

    return "查询未返回结果。"