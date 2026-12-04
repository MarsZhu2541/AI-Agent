import operator
from typing import Annotated

from langgraph.graph.message import add_messages
from typing_extensions import NotRequired, TypedDict


class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    lore_context: NotRequired[str]
    sql_retry_count: NotRequired[int]
