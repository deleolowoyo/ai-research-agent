"""
agent/tools.py – Tool definitions and the ToolRegistry used by ResearchAgent.

This module will contain:

1. Individual tool functions
   Each tool is a plain Python async function that accepts structured input
   (validated via Pydantic) and returns a string result that can be passed
   back to the model as a tool_result block.

   Planned initial tools:
       web_search(query: str) -> str
           Full-text web search via an external search API (e.g. Brave, Serper,
           or DuckDuckGo).  Returns the top-N results as a formatted string.

       fetch_url(url: str) -> str
           Fetches a URL using httpx, strips HTML tags, and returns the cleaned
           text body.  Useful for reading articles, docs, or data pages.

       calculate(expression: str) -> str
           Safe numeric expression evaluator for quick arithmetic the model
           should not attempt to do in its head.

2. Tool schemas (Anthropic tool_use format)
   Each tool function is paired with an Anthropic-compatible JSON schema dict
   that is passed to the API in the `tools` parameter so the model knows what
   tools are available and what arguments to supply.

3. ToolRegistry
   A lightweight registry that:
       - Stores tool schemas (for the API request).
       - Maps tool names to their implementation functions (for dispatch).
       - Provides a single dispatch(name, input_dict) coroutine used by the
         agent loop.

Key symbols to implement:
    tool_registry: ToolRegistry   (module-level singleton)
    ToolRegistry
        register(schema, fn) -> None
        get_schemas() -> list[dict]
        dispatch(name: str, input_dict: dict) -> str
"""

# TODO: implement ToolRegistry and individual tools


class ToolRegistry:
    """Placeholder – implementation coming in a future step."""

    pass


tool_registry = ToolRegistry()
