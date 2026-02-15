"""
agent/__init__.py – Public surface of the agent package.

Re-exports the primary symbols that callers outside this package need so
they can write:

    from agent import ResearchAgent, tool_registry

instead of reaching into submodules directly.  Actual implementations live
in the submodules below; this file only does import re-exporting once those
modules are implemented.

Submodule summary:
    core.py    – ResearchAgent class and the main agentic loop.
    tools.py   – Tool definitions and the ToolRegistry used by the agent.
    prompts.py – System-prompt templates kept separate from business logic.
    models.py  – Pydantic data models shared across the package.
"""

# TODO: uncomment once submodules are implemented.
# from agent.core import ResearchAgent
# from agent.tools import tool_registry
# from agent.models import ResearchRequest, ResearchResult

__all__: list[str] = [
    # "ResearchAgent",
    # "tool_registry",
    # "ResearchRequest",
    # "ResearchResult",
]
