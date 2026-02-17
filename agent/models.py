"""
agent/models.py – Pydantic v2 data models shared across the agent package.

All models in this file are the single source of truth for the shapes that
flow through the agent loop.  Using Pydantic v2 means:
    - Fields are validated and type-coerced at construction time.
    - JSON serialisation is zero-boilerplate: model.model_dump_json(indent=2).
    - Schemas can be exported for documentation or API contracts.

Model hierarchy
───────────────
  ToolName          (StrEnum)   – Closed set of tools the agent may call.
  ToolCall          (BaseModel) – A single tool invocation chosen by the agent.
  ToolResult        (BaseModel) – The outcome returned after executing a ToolCall.
  AgentStep         (BaseModel) – One Plan → Act → Observe step in the loop.
  ResearchPlan      (BaseModel) – The agent's upfront decomposition of the question.
  AgentResponse     (BaseModel) – The final structured answer delivered to the caller.
"""

from __future__ import annotations

import enum
from datetime import datetime, timezone

from pydantic import BaseModel, Field


# ── ToolName ──────────────────────────────────────────────────────────────────

class ToolName(str, enum.Enum):
    """Closed enumeration of every tool the agent is allowed to invoke.

    Using a StrEnum (str + Enum) means:
        - Values compare equal to plain strings: ToolName.web_search == "web_search"
        - JSON serialisation produces the string value, not "ToolName.web_search".
        - The ToolRegistry and prompt-builder can iterate over ToolName members to
          auto-generate tool descriptions without maintaining a separate list.
    """

    web_search = "web_search"
    calculator = "calculator"
    document_analyzer = "document_analyzer"


# ── ToolCall ──────────────────────────────────────────────────────────────────

class ToolCall(BaseModel):
    """Records a single tool invocation decided by the agent during a step.

    The `reasoning` field is intentionally required (no default).  Forcing the
    agent to supply a reason before every tool call is a key observability
    mechanism — it makes the audit log human-readable and helps diagnose
    cases where the agent is calling tools unnecessarily or in the wrong order.
    """

    tool_name: ToolName = Field(
        description="The tool to invoke, chosen from the ToolName enum.",
    )
    arguments: dict = Field(
        default_factory=dict,
        description="Keyword arguments forwarded verbatim to the tool function.",
    )
    reasoning: str = Field(
        description=(
            "The agent's explanation of why it chose this tool at this step.  "
            "Critical for observability and debugging the agent's decision-making."
        ),
    )


# ── ToolResult ────────────────────────────────────────────────────────────────

class ToolResult(BaseModel):
    """The outcome returned by the ToolRegistry after executing a ToolCall.

    Separating `success` from `error` allows downstream code to branch on the
    boolean flag without doing string-matching on `result`.  When `success` is
    False, `error` always contains a human-readable explanation; `result` may
    still contain partial output if the tool produced any before failing.
    """

    tool_name: ToolName = Field(
        description="Mirrors ToolCall.tool_name so results can be correlated "
                    "without needing the original ToolCall object.",
    )
    success: bool = Field(
        description="True when the tool completed without raising an exception.",
    )
    result: str = Field(
        description="The tool's output as a plain string ready to be injected "
                    "into the model's context window.",
    )
    error: str | None = Field(
        default=None,
        description="Human-readable error message when success=False; None otherwise.",
    )
    execution_time_ms: float = Field(
        default=0.0,
        ge=0.0,
        description="Wall-clock time the tool took to execute, in milliseconds.  "
                    "Used for performance profiling and detecting slow tools.",
    )


# ── AgentStep ─────────────────────────────────────────────────────────────────

class AgentStep(BaseModel):
    """A single step in the agent's Plan → Act → Observe reasoning chain.

    One AgentStep is created per loop iteration.  The agent writes its `thought`
    first (the Plan phase), then populates `tool_calls` (Act), then `tool_results`
    (Observe).  Storing the full step log enables post-hoc debugging, cost
    analysis (count total tool calls), and replay.

    The `timestamp` defaults to the moment the step object is constructed, giving
    a free audit trail without extra instrumentation.
    """

    step_number: int = Field(
        ge=1,
        description="1-based index of this step within the current agent run.",
    )
    thought: str = Field(
        description="The agent's internal reasoning at the start of this step — "
                    "what it knows, what it still needs, and what it plans to do.",
    )
    tool_calls: list[ToolCall] = Field(
        default_factory=list,
        description="Tool invocations the agent decided to make during this step.  "
                    "Empty when the agent determined no tool was needed.",
    )
    tool_results: list[ToolResult] = Field(
        default_factory=list,
        description="Results returned for each ToolCall, in matching order.",
    )
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="UTC timestamp of when this step was created.  "
                    "Auto-populated; callers do not need to set this.",
    )


# ── ResearchPlan ──────────────────────────────────────────────────────────────

class ResearchPlan(BaseModel):
    """The agent's structured decomposition of the research question.

    Generated at the start of an agent run (before any tools are called) by
    asking the model to think step-by-step about what it needs to find out.
    Storing the plan separately makes it easy to:
        - Show the user what the agent intends to do before it acts.
        - Detect when the agent drifts from its original plan mid-run.
        - Compare planned_tools to actually-used tools for efficiency analysis.
    """

    original_question: str = Field(
        description="The verbatim business question posed by the user.",
    )
    sub_questions: list[str] = Field(
        description="The question broken down into a list of specific, answerable "
                    "sub-questions.  Each sub-question should map to one tool call.",
    )
    planned_tools: list[ToolName] = Field(
        description="Ordered list of tools the agent expects to need, derived from "
                    "the sub-questions.  May differ from tools actually used.",
    )
    approach: str = Field(
        description="A short prose summary of the agent's overall research strategy "
                    "for this question.",
    )


# ── AgentResponse ─────────────────────────────────────────────────────────────

class AgentResponse(BaseModel):
    """The final structured output delivered to the caller after the agent loop ends.

    Intentionally minimal: callers that need the full audit trail (step log,
    timing, plan) should use AgentStep and ResearchPlan directly.  AgentResponse
    is the clean, user-facing contract — stable across internal refactors.
    """

    question: str = Field(
        description="Echo of the original question, confirming which question "
                    "this response answers.",
    )
    answer: str = Field(
        description="The agent's synthesised, evidence-based answer to the question.",
    )
    steps: list[AgentStep] = Field(
        default_factory=list,
        description="Full audit trail of every Plan → Act → Observe step taken "
                    "during this research run.  Empty when the model answered in "
                    "the planning phase without entering the main loop.",
    )
