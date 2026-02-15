# AI Research Agent

A production-grade agentic AI system that accepts business questions, autonomously uses tools to research them, and delivers structured, source-cited recommendations.

---

## Table of Contents

1. [Architecture Overview](#architecture-overview)
2. [The Agent Loop Pattern](#the-agent-loop-pattern)
3. [The Tool Use Pattern](#the-tool-use-pattern)
4. [Project Structure](#project-structure)
5. [Quick Start](#quick-start)
6. [Configuration Reference](#configuration-reference)

---

## Architecture Overview

The agent is built on the **Anthropic Messages API** with native tool use.  The core idea is simple: instead of a single prompt → response round-trip, the agent maintains a rolling conversation and is given a set of tools it can call autonomously until it is confident enough to produce a final answer.

```
User Question
     │
     ▼
┌──────────────────────────────────────────┐
│            ResearchAgent.run()           │
│                                          │
│   ┌──────┐   ┌─────┐   ┌─────────┐      │
│   │ PLAN │──▶│ ACT │──▶│ OBSERVE │      │
│   └──────┘   └─────┘   └─────────┘      │
│       ▲                      │           │
│       │       ┌─────────┐   │           │
│       └───────│ REFLECT │◀──┘           │
│               └─────────┘               │
│                    │                     │
│              (final answer?)             │
│                    │                     │
└────────────────────┼─────────────────────┘
                     ▼
              ResearchResult
```

The loop runs inside `ResearchAgent.run()` and terminates either when the model stops issuing tool calls (it has a final answer) or when `MAX_AGENT_STEPS` is reached (safety ceiling).

---

## The Agent Loop Pattern

Each iteration of the loop follows four phases:

### 1. Plan
The agent sends the full message history (including all previous tool calls and their results) to the model.  The model reads the accumulated context and decides what to do next: either call more tools or produce a final answer.

```
messages = [
    {"role": "user",      "content": original_question},
    {"role": "assistant", "content": [tool_use_block, ...]},
    {"role": "user",      "content": [tool_result_block, ...]},
    ...
]
response = anthropic.messages.create(model=..., tools=..., messages=messages)
```

### 2. Act
If the model returned one or more `tool_use` content blocks, the agent dispatches each one to the `ToolRegistry`:

```
for tool_call in response.tool_use_blocks:
    result = await tool_registry.dispatch(tool_call.name, tool_call.input)
```

Tool dispatch is sequential by default but can be made concurrent (tools are independent and pure).

### 3. Observe
Each tool result is packaged as a `tool_result` block and appended to the message history so the model can read it in the next Plan phase:

```
messages.append({
    "role": "user",
    "content": [
        {"type": "tool_result", "tool_use_id": tool_call.id, "content": result}
        for tool_call, result in zip(tool_calls, results)
    ]
})
```

### 4. Reflect
If the model response contains a final text answer (no more `tool_use` blocks), the loop exits and the text is parsed into a `ResearchResult`.  If the loop is approaching `MAX_AGENT_STEPS`, a reflection prompt is injected asking the model to synthesise what it knows so far.

---

## The Tool Use Pattern

Tools are defined in `agent/tools.py` following the Anthropic tool schema format and registered with the module-level `tool_registry` singleton.

### Schema (sent to the API)

```python
{
    "name": "web_search",
    "description": "Search the web for recent information on a topic.",
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "The search query string."
            }
        },
        "required": ["query"]
    }
}
```

### Implementation (called by the agent)

```python
async def web_search(query: str) -> str:
    """Full-text web search. Returns top results as a formatted string."""
    # ... httpx call to search API ...
    return formatted_results
```

### Registration

```python
tool_registry.register(schema=web_search_schema, fn=web_search)
```

The agent passes `tool_registry.get_schemas()` to every API call so the model always knows exactly which tools are available.

---

## Project Structure

```
ai-research-agent/
│
├── agent/                    # Core agent package
│   ├── __init__.py           # Public re-exports (ResearchAgent, tool_registry)
│   ├── core.py               # ResearchAgent class + agentic loop
│   ├── tools.py              # Tool functions, schemas, and ToolRegistry
│   ├── prompts.py            # System-prompt templates (separate from logic)
│   └── models.py             # Pydantic models: Request, Result, ToolCall, etc.
│
├── config.py                 # Config class loading from .env via python-dotenv
├── main.py                   # CLI entry point (argparse + rich output)
│
├── requirements.txt          # Pinned runtime dependencies
├── .env.example              # Template for local environment configuration
└── README.md                 # This file
```

### Module responsibilities at a glance

| File | Responsibility |
|------|---------------|
| `config.py` | Single source of truth for all settings. Loads `.env`, validates, exposes typed fields. |
| `agent/models.py` | Pydantic v2 data shapes for inputs, outputs, and intermediate state. |
| `agent/prompts.py` | Prompt strings as named constants. Keeps LLM copy out of Python logic. |
| `agent/tools.py` | Tool implementations + Anthropic-format schemas + ToolRegistry dispatcher. |
| `agent/core.py` | `ResearchAgent` class. Owns the Plan→Act→Observe→Reflect loop. |
| `main.py` | CLI bootstrap: parse args, load config, invoke agent, render results. |

---

## Quick Start

```bash
# 1. Clone and enter the project
git clone <repo-url>
cd ai-research-agent

# 2. Create a virtual environment
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure the environment
cp .env.example .env
#  ↳ Open .env and set ANTHROPIC_API_KEY=sk-ant-...

# 5. Run the agent (once core.py is implemented)
python main.py "What are the top AI chip suppliers competing with NVIDIA in 2025?"
```

---

## Configuration Reference

All settings are read from environment variables (or a `.env` file).  See `.env.example` for the full template.

| Variable | Default | Description |
|----------|---------|-------------|
| `ANTHROPIC_API_KEY` | *(required)* | Your Anthropic API key. |
| `DEFAULT_MODEL` | `claude-sonnet-4-20250514` | Claude model ID used by the agent. |
| `MAX_AGENT_STEPS` | `10` | Hard ceiling on loop iterations. Prevents runaway agents. |
| `VERBOSE` | `true` | Print step-by-step progress to stdout. Set `false` in production. |

Configuration warnings (missing key, unknown model, dangerously high step count) are surfaced at startup via `Config.validate_config()` and printed using `rich` — they are non-fatal so the application can still start with degraded functionality.
