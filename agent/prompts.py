"""
agent/prompts.py – System-prompt templates, separated from business logic.

Keeping prompts in their own module:
    - Makes them easy to audit, version, and A/B test without touching agent
      logic.
    - Allows non-engineer stakeholders to review and edit prompt copy without
      needing to understand the surrounding Python.
    - Avoids long multiline strings polluting core.py.

Planned contents:

SYSTEM_PROMPT_TEMPLATE
    The primary system prompt injected at the start of every agent session.
    Instructs the model on its role (senior research analyst), the tools
    available to it, the expected output format (structured JSON matching
    ResearchResult), and the behavioural guardrails (cite sources, be
    concise, flag low-confidence findings).

    Accepts one format variable:
        {tool_descriptions}  – auto-generated from ToolRegistry.get_schemas()
                               so the prompt stays in sync with available tools.

REFLECTION_PROMPT
    A short follow-up prompt appended when the agent loop detects the model
    is about to exceed MAX_AGENT_STEPS.  Asks the model to synthesise what it
    has found so far into a partial answer rather than stopping abruptly.

ERROR_RECOVERY_PROMPT
    Injected when a tool returns an error string.  Encourages the model to
    either retry with different arguments or try an alternative approach
    instead of giving up.

Helper functions to implement:
    build_system_prompt(tool_descriptions: str) -> str
        Renders SYSTEM_PROMPT_TEMPLATE with the provided tool descriptions.

    build_reflection_prompt(steps_used: int, max_steps: int) -> str
        Renders REFLECTION_PROMPT with the current step counts.
"""

# TODO: implement prompt templates and helper functions

SYSTEM_PROMPT_TEMPLATE: str = ""  # placeholder
REFLECTION_PROMPT: str = ""  # placeholder
ERROR_RECOVERY_PROMPT: str = ""  # placeholder


def build_system_prompt(tool_descriptions: str) -> str:
    """Placeholder – renders SYSTEM_PROMPT_TEMPLATE with tool descriptions."""
    pass


def build_reflection_prompt(steps_used: int, max_steps: int) -> str:
    """Placeholder – renders REFLECTION_PROMPT with step-count context."""
    pass
