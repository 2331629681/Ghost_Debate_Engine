<div align="center">

# Ghost Debate Engine

**A stateful multi-agent philosophical debate CLI built on LangGraph — pitting simulated Hegel against Deleuze across structured rounds.**

<p>
  <a href="README_ZH.md">简体中文</a> ·
  <a href="CODE_DECONSTRUCTION.md">源码拆解文档</a> ·
  <a href="#state-graph-architecture">Architecture</a> ·
  <a href="#quick-start">Quick Start</a>
</p>

<p>
  <a href="https://github.com/Daemon0228/Ghost_Debate_Engine/actions/workflows/ci.yml"><img src="https://github.com/Daemon0228/Ghost_Debate_Engine/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776ab?style=flat-square" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/Orchestration-LangGraph-0f766e?style=flat-square" alt="LangGraph" />
  <img src="https://img.shields.io/badge/License-MIT-2563eb?style=flat-square" alt="MIT License" />
</p>

</div>

---

## Overview

**Ghost Debate Engine** (*《系统之外的幽灵》*) is a lightweight reference implementation of **cyclic multi-agent orchestration** using LangGraph. Given any Chinese debate topic, two distinct philosophical personas (**Hegel** vs. **Deleuze**) take turns responding while reading each other's latest arguments through a shared graph state until a deterministic round-limit stop condition is met.

---

## State Graph Architecture

```mermaid
flowchart LR
    Start(("Topic Input")) --> H["Hegel Node<br/>(Dialectical Synthesis Persona)"]
    H -->|"Append to Shared History"| D["Deleuze Node<br/>(Difference & Rhizome Persona)"]
    D -->|"Conditional Edge:<br/>round < max_rounds"| H
    D -->|"round >= max_rounds"| End(("Debate Complete"))
```

### Repository Structure

| File | Responsibility |
| :--- | :--- |
| `config/prompts.py` | Persona system prompts and stylistic constraints for Hegel and Deleuze |
| `core/state.py` | Shared `DebateState` schema passed across LangGraph transitions |
| `core/nodes.py` | LLM invocation nodes and turn-by-turn message formatting |
| `core/graph.py` | LangGraph `StateGraph` compilation, turn routing, and termination edge |
| `main.py` | CLI entry point with `--max-rounds` control and streaming turn output |
| `CODE_DECONSTRUCTION.md` | Deep-dive walkthrough of graph state design and multi-agent control flow |

---

## Quick Start

Requires Python 3.10+ and any OpenAI-compatible API endpoint (defaults to DeepSeek):

```bash
python -m pip install -r requirements.txt

# Configure your OpenAI-compatible endpoint
export OPENAI_API_KEY="your-api-key"
# Optional overrides:
# export OPENAI_BASE_URL="https://api.deepseek.com"
# export LLM_MODEL="deepseek-chat"

python main.py "当 AI 能替人写作，写作课应该考什么？" --max-rounds 2
```

> All statements are model-generated simulations for experimental multi-agent interaction.

## License

Released under the [MIT License](LICENSE).
