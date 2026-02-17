"""
agent/__init__.py – Public surface of the agent package.

Exposes the primary symbols callers need so they can write:

    from agent import ResearchAgent
    from agent import AgentResponse, ResearchPlan

instead of reaching into submodules directly.  Implementation lives in:

    core.py    – ResearchAgent class and the main agentic loop.
    tools.py   – Tool definitions, implementations, and ToolRegistry.
    prompts.py – System-prompt templates kept separate from business logic.
    models.py  – Pydantic v2 data models shared across the package.
"""

from agent.core import ResearchAgent
from agent.models import AgentResponse, ResearchPlan

__all__: list[str] = [
    "ResearchAgent",
    "AgentResponse",
    "ResearchPlan",
]
