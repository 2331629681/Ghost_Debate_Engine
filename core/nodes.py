from __future__ import annotations

import os
import json
import urllib.request
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from config.prompts import HEGEL_SYSTEM_PROMPT, DELEUZE_SYSTEM_PROMPT
from .state import AgentState


def call_deepseek_api(system_prompt: str, history_messages: list) -> str:
    """使用 Python 内置库直接调用 DeepSeek API，彻底绕过 pip 依赖与代理限制"""
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("未检测到 OPENAI_API_KEY 环境变量！")
        
    base_url = os.environ.get("OPENAI_BASE_URL", "https://api.deepseek.com").rstrip("/")
    model = os.environ.get("LLM_MODEL", "deepseek-chat")
    temperature = float(os.environ.get("LLM_TEMPERATURE", "0.85"))
    max_tokens = int(os.environ.get("LLM_MAX_TOKENS", "2048"))

    # 组装消息体
    api_messages = [{"role": "system", "content": system_prompt}]
    
    for msg in history_messages:
        if isinstance(msg, SystemMessage):
            continue  
        role = "assistant" if isinstance(msg, AIMessage) else "user"
        api_messages.append({"role": role, "content": msg.content})

    payload = {
        "model": model,
        "messages": api_messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False
    }

    req = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}"
        },
        method="POST"
    )

    try:
        with urllib.request.urlopen(req) as response:
            res_json = json.loads(response.read().decode("utf-8"))
            return res_json["choices"][0]["message"]["content"]
    except Exception as e:
        return f"[API 调用底层异常]: {str(e)}"


def hegel_node(state: AgentState):
    history = state["messages"]
    current_history = list(history)
    
    if current_history and getattr(current_history[-1], "name", None) == "Deleuze":
        last_content = current_history[-1].content
        provocation = f"[观察到劣等的碎片化话语：{last_content}]，请立即用绝对精神碾碎它，拒绝任何妥协！"
        current_history[-1] = HumanMessage(content=provocation)

    response_text = call_deepseek_api(HEGEL_SYSTEM_PROMPT, current_history)
    msg = AIMessage(content=response_text)
    msg.name = "Hegel"
    return {"messages": [msg], "turn_count": state.get("turn_count", 0)}


def deleuze_node(state: AgentState):
    history = state["messages"]
    current_history = list(history)
    
    if current_history and getattr(current_history[-1], "name", None) == "Hegel":
        last_content = current_history[-1].content
        provocation = f"[警告：侦测到国家机器的总体性暴政：{last_content}]，启动游牧战争机器，寻找其逻辑断裂点进行爆破！"
        current_history[-1] = HumanMessage(content=provocation)

    response_text = call_deepseek_api(DELEUZE_SYSTEM_PROMPT, current_history)
    msg = AIMessage(content=response_text)
    msg.name = "Deleuze"
    return {"messages": [msg], "turn_count": state.get("turn_count", 0) + 1}