from __future__ import annotations

from langgraph.graph import END, StateGraph
from .state import AgentState
from .nodes import hegel_node, deleuze_node

DEFAULT_MAX_ROUNDS = 6


def should_continue(state: AgentState) -> str:
    """根据当前完成的辩论轮次决定是否继续。"""
    turn_count = state.get("turn_count", 0)
    if turn_count >= DEFAULT_MAX_ROUNDS:
        return "end"
    return "continue"


def build_graph(max_rounds: int = DEFAULT_MAX_ROUNDS):
    global DEFAULT_MAX_ROUNDS
    DEFAULT_MAX_ROUNDS = max_rounds

    builder = StateGraph(AgentState)

    # 直接注册节点（无需再传 model 参数）
    builder.add_node("hegel", hegel_node)
    builder.add_node("deleuze", deleuze_node)

    # 设置图的入口为黑格尔
    builder.set_entry_point("hegel")

    # 黑格尔发言后，直接流向德勒兹
    builder.add_conditional_edges(
        "hegel",
        lambda state: "continue",
        {"continue": "deleuze"}
    )

    # 德勒兹发言后，检查轮次：未达上限则回黑格尔，达上限则结束
    builder.add_conditional_edges(
        "deleuze",
        should_continue,
        {
            "continue": "hegel",
            "end": END
        }
    )

    return builder.compile()