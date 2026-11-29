"""LangGraph 共享状态定义。"""

from __future__ import annotations

from typing import Annotated, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """辩论图在节点之间传递的内存状态。"""

    messages: Annotated[list[BaseMessage], add_messages]
    # turn_count 表示已经完成的“黑格尔 + 德勒兹”完整辩论轮次。
    turn_count: int
