"""“系统之外的幽灵”多智能体辩论 CLI。

用法：python debate_main.py "人工智能是否会改变劳动的概念？"
"""

from __future__ import annotations

import argparse

from langchain_core.messages import HumanMessage
from core.graph import DEFAULT_MAX_ROUNDS, build_graph


def main() -> None:
    parser = argparse.ArgumentParser(description="系统之外的幽灵：多智能体辩论引擎")
    parser.add_argument("topic", nargs="?", help="要讨论的社会议题")
    parser.add_argument("--max-rounds", type=int, default=DEFAULT_MAX_ROUNDS)
    args = parser.parse_args()

    topic = args.topic or input("请输入社会议题：").strip()
    if not topic:
        raise SystemExit("社会议题不能为空")

    graph = build_graph(max_rounds=args.max_rounds)
    initial_state = {"messages": [HumanMessage(content=topic)], "turn_count": 0}

    print(f"\n[系统启动] 辩证法与精神分裂引擎已激活，正在对撞议题：「{topic}」...\n")

    for event in graph.stream(initial_state, stream_mode="updates"):
        for node_name, update in event.items():
            for message in update.get("messages", []):
                print(f"\n[{node_name}]\n{message.content}")


if __name__ == "__main__":
    main()