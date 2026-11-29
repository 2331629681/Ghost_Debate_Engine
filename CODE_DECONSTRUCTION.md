# 《系统之外的幽灵：核心源码解构指南》

> 本文严格依据当前工作区源码编写。所谓 LangGraph “魔法”，最终都可以还原成 Python 字典、函数调用、列表合并、条件分支，以及一次 HTTP POST 请求。

## 0. 系统启动后的真实数据流

```text
终端字符串 → argparse → topic
    → HumanMessage → 初始 AgentState
    → graph.stream()
    → hegel_node → call_deepseek_api → DeepSeek HTTP 响应
    → AIMessage(name="Hegel") → State 合并
    → deleuze_node → call_deepseek_api → DeepSeek HTTP 响应
    → AIMessage(name="Deleuze") → State 合并、turn_count += 1
    → should_continue() → 回到 hegel 或 END
```

默认最多 6 个完整回合。`--max-rounds 2` 时，执行 2 次黑格尔和 2 次德勒兹。

重要事实：当前的 `graph.stream(..., stream_mode="updates")` 是节点更新流，不是 token 流；HTTP payload 明确使用 `"stream": False`，所以每个 Agent 完整回答后才打印。

---

## 1. `core/state.py`：全局共享内存

源码：

```python
from __future__ import annotations
from typing import Annotated, TypedDict
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

class AgentState(TypedDict):
    """辩论图在节点之间传递的内存状态。"""
    messages: Annotated[list[BaseMessage], add_messages]
    turn_count: int
```

### 1.1 `TypedDict` 的本质

`TypedDict` 不会创建数据库、类实例或特殊内存容器。运行时仍然是普通字典：

```python
state = {
    "messages": [HumanMessage(content="社会议题")],
    "turn_count": 0,
}
```

它主要服务静态检查和开发者阅读，声明“这个字典应该有哪几个键、每个键是什么类型”。它不像 `dataclass` 一样自动生成构造函数，也不会自动阻止运行时写入错误字段。

`messages` 是 `BaseMessage` 列表，里面可以放 `HumanMessage`、`AIMessage`、`SystemMessage`。`turn_count` 是普通整数，节点返回的新值会覆盖旧值。

### 1.2 `Annotated` 与 Reducer

```python
messages: Annotated[list[BaseMessage], add_messages]
```

第一部分是数据类型；第二部分是更新规则。没有 Reducer 时，逻辑接近：

```python
state["messages"] = node_update["messages"]
```

节点只返回一条新消息，旧对话就会消失。绑定 `add_messages` 后，逻辑接近：

```python
merged = add_messages(old_messages, node_messages)
```

因此数据流类似：

```text
[HumanMessage]
    + [Hegel AIMessage]
    = [HumanMessage, Hegel AIMessage]
    + [Deleuze AIMessage]
    = [HumanMessage, Hegel AIMessage, Deleuze AIMessage]
```

这不是严格意义上的链表。底层通常仍是列表；`add_messages` 是一个带消息 ID 合并规则的 reducer。普通新消息通常追加，同 ID 消息可以更新已有消息。它解决的是“节点只返回增量，框架仍保留完整历史”的问题。

State 是进程内内存：保存用户消息、模型回复和回合数，不保存 API Key、HTTP 连接或持久化记录；程序退出后全部消失。

---

## 2. `core/nodes.py`：算力插座与状态变异

当前节点文件使用标准库 `urllib`，没有依赖 `langchain-openai` 来发请求。导入关系是：

```python
import os
import json
import urllib.request
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from config.prompts import HEGEL_SYSTEM_PROMPT, DELEUZE_SYSTEM_PROMPT
from .state import AgentState
```

- `os` 读终端环境变量。
- `json` 编解码请求和响应。
- `urllib.request` 直接做 HTTP。
- 消息类负责把文本标记成 user/assistant/system。

### 2.1 `call_deepseek_api` 逐行拆解

```python
def call_deepseek_api(system_prompt: str, history_messages: list) -> str:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("未检测到 OPENAI_API_KEY 环境变量！")
```

变量名虽然叫 `OPENAI_API_KEY`，但当前默认服务是 DeepSeek；它只是 OpenAI-compatible API 的 Bearer Token。Key 不写入源码，也不进入 State。

```python
base_url = os.environ.get("OPENAI_BASE_URL", "https://api.deepseek.com").rstrip("/")
model = os.environ.get("LLM_MODEL", "deepseek-chat")
temperature = float(os.environ.get("LLM_TEMPERATURE", "0.85"))
max_tokens = int(os.environ.get("LLM_MAX_TOKENS", "2048"))
```

这里把字符串配置转换成 HTTP 参数。`rstrip("/")` 防止 URL 拼出双斜杠；非法数字会立即抛出 `ValueError`。

先放入当前角色的系统消息：

```python
api_messages = [{"role": "system", "content": system_prompt}]
```

然后转换历史：

```python
for msg in history_messages:
    if isinstance(msg, SystemMessage):
        continue
    role = "assistant" if isinstance(msg, AIMessage) else "user"
    api_messages.append({"role": role, "content": msg.content})
```

`SystemMessage` 被跳过，避免旧系统指令污染当前角色。`AIMessage` 映射为 `assistant`，其他历史消息映射为 `user`。这是项目手写的协议适配，不是 LangGraph 自动完成的。

```python
payload = {
    "model": model,
    "messages": api_messages,
    "temperature": temperature,
    "max_tokens": max_tokens,
    "stream": False,
}
```

最终业务数据就是普通 JSON：模型名、消息数组、温度、输出上限，以及关闭 token 流。

```python
req = urllib.request.Request(
    f"{base_url}/chat/completions",
    data=json.dumps(payload).encode("utf-8"),
    headers={
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    },
    method="POST",
)
```

这就是“抛弃臃肿 SDK”的底层事实：拼 URL，JSON 编码 Body，设置两个 Header，指定 POST。没有魔法。

```python
try:
    with urllib.request.urlopen(req) as response:
        res_json = json.loads(response.read().decode("utf-8"))
        return res_json["choices"][0]["message"]["content"]
except Exception as e:
    return f"[API 调用底层异常]: {str(e)}"
```

程序等待完整响应，读取字节、UTF-8 解码、解析 JSON，再取出 `choices[0].message.content`。异常当前被伪装成普通文本，这会掩盖 HTTP 状态码和网络根因；生产代码应记录并重新抛出异常。使用 `urllib` 也不保证绕过企业代理，它只是减少第三方 SDK 依赖。

### 2.2 `hegel_node` 与 `deleuze_node`

黑格尔节点：

```python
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
```

`list(history)` 是浅复制：节点在临时列表上改写上一条德勒兹消息，不直接改写全局列表。然后把上一条内容包装成 HumanMessage 形式的挑衅，再调用黑格尔 API。

德勒兹节点完全同构：

```python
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
```

关键点：System Prompt 没有写入全局 State。真实路径是：

```text
State 历史 → current_history 临时副本
            → call_deepseek_api(system_prompt, history)
            → api_messages[0] = {role: "system", ...}
            → HTTP 请求
State ← 只接收返回的 AIMessage
```

因此这是“请求级动态注入”，不是“State 级永久插入”。导入 `SystemMessage` 只用于跳过历史系统消息；当前代码没有把新的 `SystemMessage` 放进 `state["messages"]`。

---

## 3. `core/graph.py`：控制论与图网络

### 3.1 `StateGraph` 是什么

```python
from langgraph.graph import END, StateGraph
from .state import AgentState
from .nodes import hegel_node, deleuze_node

builder = StateGraph(AgentState)
```

最朴素的解释：

```text
节点 = 函数
边   = 下一步去哪儿
状态 = 每个函数读写的字典
```

`StateGraph` 不是神经网络，不会自行思考。它是一个带状态合并规则的有向图构建器：注册函数、注册边，最后编译成调度器。

### 3.2 `should_continue`：终止开关

```python
def should_continue(state: AgentState) -> str:
    turn_count = state.get("turn_count", 0)
    if turn_count >= DEFAULT_MAX_ROUNDS:
        return "end"
    return "continue"
```

这就是普通 `if/else`：德勒兹完成后的轮次达到上限，返回 `end`；否则返回 `continue`。返回值是路由标签，后面的映射表把标签翻译成实际目的地。

### 3.3 构建和连接节点

```python
def build_graph(max_rounds: int = DEFAULT_MAX_ROUNDS):
    global DEFAULT_MAX_ROUNDS
    DEFAULT_MAX_ROUNDS = max_rounds

    builder = StateGraph(AgentState)
    builder.add_node("hegel", hegel_node)
    builder.add_node("deleuze", deleuze_node)
```

`add_node` 把字符串 ID 与 Python 函数绑定。这里有一个维护风险：`build_graph` 修改模块全局 `DEFAULT_MAX_ROUNDS`。单次 CLI 没问题，但同一进程多次构图或并发运行时，图之间可能互相污染轮次配置。更好的实现是用闭包捕获 `max_rounds`，不要改全局变量。

入口和第一条路由：

```python
builder.set_entry_point("hegel")

builder.add_conditional_edges(
    "hegel",
    lambda state: "continue",
    {"continue": "deleuze"},
)
```

入口是黑格尔。黑格尔之后的 lambda 无条件返回 `continue`，映射到 `deleuze`，因此黑格尔说完必然交给德勒兹。

德勒兹之后是循环或终止：

```python
builder.add_conditional_edges(
    "deleuze",
    should_continue,
    {
        "continue": "hegel",
        "end": END,
    },
)

return builder.compile()
```

控制流就是：

```text
deleuze
  ↓ should_continue(state)
  ├─ "continue" → hegel
  └─ "end"      → END
```

`compile()` 不是把代码编译成机器码，而是把节点表、边表、状态字段更新规则组合成可执行图对象。

---

## 4. `debate_main.py`：引擎点火器

### 4.1 `argparse` 捕获终端参数

```python
import argparse
from langchain_core.messages import HumanMessage
from core.graph import DEFAULT_MAX_ROUNDS, build_graph
```

入口当前不依赖 `python-dotenv`。它不会自动加载 `.env`，只读取当前进程已有的环境变量。

```python
parser = argparse.ArgumentParser(description="系统之外的幽灵：多智能体辩论引擎")
parser.add_argument("topic", nargs="?", help="要讨论的社会议题")
parser.add_argument("--max-rounds", type=int, default=DEFAULT_MAX_ROUNDS)
args = parser.parse_args()
```

命令：

```powershell
python debate_main.py "算法推荐是否切碎了主体？" --max-rounds 2
```

解析后近似得到：

```python
args.topic == "算法推荐是否切碎了主体？"
args.max_rounds == 2
```

`nargs="?"` 允许不提供议题；这时退回交互式输入：

```python
topic = args.topic or input("请输入社会议题：").strip()
if not topic:
    raise SystemExit("社会议题不能为空")
```

### 4.2 构造初始状态并点火

```python
graph = build_graph(max_rounds=args.max_rounds)
initial_state = {"messages": [HumanMessage(content=topic)], "turn_count": 0}

print(f"\n[系统启动] 辩证法与精神分裂引擎已激活，正在对撞议题：「{topic}」...\n")
```

第一行生成调度图；第二行构造普通字典形式的第一份共享内存；第三行只负责终端提示，不进入 State，也不发送给模型。

### 4.3 `graph.stream` 与双层循环

```python
for event in graph.stream(initial_state, stream_mode="updates"):
    for node_name, update in event.items():
        for message in update.get("messages", []):
            print(f"\n[{node_name}]\n{message.content}")
```

第一层等待图产生下一个节点更新。图按入口和边执行：

```text
initial_state → hegel → 合并 → deleuze → 合并 → 路由
                                      ↘ hegel / END
```

第二层取出事件中的节点名和更新字典。第三层遍历本次更新携带的消息，打印节点标签和文本。它不是两个线程并发互殴，而是严格串行：黑格尔 HTTP 请求返回后，德勒兹才开始；德勒兹返回后，才进行轮次判断。

一个事件大致像：

```python
{
    "hegel": {
        "messages": [AIMessage(content="...")],
        "turn_count": 0,
    }
}
```

“流式”在这里指节点更新事件流，不是底层 token 流。真正 token 流需要 API 使用 SSE/分块响应、`stream=True`，并在节点和 CLI 之间额外转发 token 事件。

---

## 5. 一次 `--max-rounds 2` 的完整时序

```text
1. hegel：turn_count=0，调用黑格尔 API
2. deleuze：turn_count=0，调用德勒兹 API，变为 1
3. should_continue：1 < 2，返回 continue
4. hegel：读取已有历史，再调用黑格尔 API
5. deleuze：调用德勒兹 API，变为 2
6. should_continue：2 >= 2，返回 end
7. END：停止
```

最终 State 通常包含 1 条用户消息、2 条黑格尔回复、2 条德勒兹回复，`turn_count == 2`。System Prompt 只存在于每次 HTTP 请求的 `messages[0]`，不作为全局历史持久消息。

---

## 6. 当前实现的硬伤与维护警告

### 6.1 不是 State 级“头部插入”

当前真正发生的是：`call_deepseek_api` 手动创建 `api_messages[0]` 为 system，然后跳过历史中的 `SystemMessage`。所以这是请求级动态注入，不是把新的 `SystemMessage` 写进 LangGraph 全局列表。

### 6.2 全局轮次变量污染

```python
global DEFAULT_MAX_ROUNDS
DEFAULT_MAX_ROUNDS = max_rounds
```

这会修改模块全局变量。单次 CLI 可以工作，但服务进程中并发构建多个图可能互相影响。应该用闭包或显式配置对象捕获 `max_rounds`，不要改全局值。

### 6.3 API 异常被伪装成模型回复

```python
except Exception as e:
    return f"[API 调用底层异常]: {str(e)}"
```

图会看似成功，但实际模型调用失败。生产代码应保留异常类型、HTTP 状态码和响应体，并让上层区分成功和失败。

### 6.4 没有 timeout

当前是：

```python
urllib.request.urlopen(req)
```

网络卡住时可能无限等待。应考虑：

```python
urllib.request.urlopen(req, timeout=60)
```

### 6.5 `urllib` 不等于自动绕过代理

原生库减少了第三方安装依赖，但不能保证穿过企业网关、代理认证、防火墙、DNS 或 TLS 限制。它只是把 Provider SDK 换成了标准库 HTTP 调用。

### 6.6 依赖边界

当前节点发 DeepSeek 请求本身只依赖标准库和 `langchain-core` 消息类；图运行仍依赖 `langgraph`。这就是“绕过模型 SDK”与“完全不需要 LangGraph”之间的区别。

---

## 7. 最小运行配置

PowerShell 中直接注入环境变量：

```powershell
$env:OPENAI_API_KEY = "你的 DeepSeek API Key"
$env:OPENAI_BASE_URL = "https://api.deepseek.com"
$env:LLM_MODEL = "deepseek-chat"
$env:LLM_TEMPERATURE = "0.85"
$env:LLM_MAX_TOKENS = "2048"

python debate_main.py "算法推荐系统是否构成微观法西斯" --max-rounds 2
```

最终系统可以被还原为：

```text
字典状态 + 函数节点 + 列表合并 + if/else 路由 + HTTP POST
    = 一个可重复执行的辩论状态机
```

看清这些基础部件，LangGraph 的“魔法”就只剩调度、校验和事件封装。