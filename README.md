# Ghost Debate Engine

《系统之外的幽灵》是一个中文辩论 CLI。输入一个议题，LangGraph 会让模拟黑格尔和德勒兹的两个角色轮流作答，并把每一轮发言交给下一位角色。

## 运行

需要 Python 和一个 OpenAI 兼容的模型接口。默认接口是 DeepSeek。请在当前终端设置 `OPENAI_API_KEY`。也可以通过 `OPENAI_BASE_URL` 和 `LLM_MODEL` 指定其他兼容接口和模型。

```powershell
python -m pip install -r requirements.txt
python main.py "当 AI 能替人写作，写作课应该考什么？" --max-rounds 2
```

## 代码

- `config/prompts.py` 定义两位角色的提示词。
- `core/graph.py` 编排辩论、共享历史和停止条件。
- `main.py` 接收议题并逐轮打印发言。

详细说明见[源码拆解](CODE_DECONSTRUCTION.md)。角色发言由模型生成，属于模拟辩论。
