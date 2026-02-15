"""
agent/core.py – The main agentic loop for the AI Research Agent.

This module will contain the ResearchAgent class, which orchestrates the
Plan → Act → Observe → Reflect cycle against the Anthropic Messages API.

Planned responsibilities:
    - Accept a ResearchRequest (see models.py) as input.
    - Maintain a running message history that is passed to the model on each
      iteration so the model has full context of what has already happened.
    - On each step:
        1. PLAN   – Send the current message history to the model and receive
                    either a final text answer or one or more tool_use blocks.
        2. ACT    – Dispatch each tool_use block to the ToolRegistry
                    (see tools.py), which finds and executes the correct tool.
        3. OBSERVE – Collect tool results and append them to the message
                    history as tool_result blocks.
        4. REFLECT – If the model returned a final text response (no more
                    tool calls), package the result as a ResearchResult and
                    return it.  Otherwise, loop back to PLAN.
    - Enforce the MAX_AGENT_STEPS ceiling from Config to prevent runaway loops.
    - Emit rich-formatted progress output when Config.verbose is True.

Key classes to implement:
    ResearchAgent
        __init__(self, config: Config) -> None
        run(self, request: ResearchRequest) -> ResearchResult
        _execute_tools(self, tool_calls: list[ToolUse]) -> list[ToolResult]
        _build_system_prompt(self) -> str
"""

# TODO: implement ResearchAgent


class ResearchAgent:
    """Placeholder – implementation coming in a future step."""

    pass
