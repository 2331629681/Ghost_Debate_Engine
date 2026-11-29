<div align="center">

# Ghost Debate Engine（系统之外的幽灵）

**基于 LangGraph 构建的多智能体哲学辩论 CLI：模拟黑格尔与德勒兹围绕给定议题展开多轮状态机交锋。**

<p>
  <a href="README.md">English</a> ·
  <a href="CODE_DECONSTRUCTION.md">源码拆解文档</a> ·
  <a href="#状态图架构">架构图</a> ·
  <a href="#快速开始">快速开始</a>
</p>

<p>
  <a href="https://github.com/Daemon0228/Ghost_Debate_Engine/actions/workflows/ci.yml"><img src="https://github.com/Daemon0228/Ghost_Debate_Engine/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776ab?style=flat-square" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/Orchestration-LangGraph-0f766e?style=flat-square" alt="LangGraph" />
  <img src="https://img.shields.io/badge/License-MIT-2563eb?style=flat-square" alt="MIT License" />
</p>

</div>

---

## 项目简介

**Ghost Debate Engine（《系统之外的幽灵》）** 是一个轻量级 **LangGraph 循环多智能体编排** 参考实现。输入任意中文辩题后，两位人格鲜明的模拟哲学家（**黑格尔** vs **德勒兹**）会在共享状态图中交替读取对方上一轮论述并展开反驳，直至触发确定性的轮次停止条件。

---

## 状态图架构

```mermaid
flowchart LR
    Start(("输入辩题")) --> H["黑格尔节点<br/>(辩证统一视角)"]
    H -->|"写入共享辩论历史"| D["德勒兹节点<br/>(差异与块茎视角)"]
    D -->|"条件边:<br/>round < max_rounds"| H
    D -->|"round >= max_rounds"| End(("辩论结束"))
```

### 核心文件说明

| 文件 | 职责 |
| :--- | :--- |
| `config/prompts.py` | 定义黑格尔与德勒兹的角色提示词与论述风格约束 |
| `core/state.py` | 定义跨节点流转的共享 `DebateState` 状态结构 |
| `core/nodes.py` | 封装模型调用节点与多轮对话上下文拼装 |
| `core/graph.py` | 编排 LangGraph `StateGraph`、轮次流转与停止条件边 |
| `main.py` | CLI 入口，支持 `--max-rounds` 参数与逐轮输出 |
| `CODE_DECONSTRUCTION.md` | 完整[源码拆解](CODE_DECONSTRUCTION.md)，详述状态机设计思路 |

---

## 快速开始

需要 Python 3.10+ 与任意 OpenAI 兼容模型接口（默认适配 DeepSeek）：

```powershell
python -m pip install -r requirements.txt

$env:OPENAI_API_KEY="your-api-key"
# 可选：自定义其他兼容接口与模型
# $env:OPENAI_BASE_URL="https://api.deepseek.com"
# $env:LLM_MODEL="deepseek-chat"

python main.py "当 AI 能替人写作，写作课应该考什么？" --max-rounds 2
```

> 角色发言均由大语言模型生成，仅作多智能体状态编排实验演示。

## License

[MIT License](LICENSE)
