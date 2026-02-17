"""
agent/memory.py – ConversationMemory: cross-question context for the agent.

WHY MEMORY IS A SEPARATE MODULE
────────────────────────────────
The agent loop (core.py) is stateless by design — each run() call is an
independent research task.  ConversationMemory adds a lightweight stateful
layer on top: it remembers what questions were asked and what was found, then
injects a concise summary into the next question so the model can build on
prior findings rather than starting from scratch.

This is intentionally shallow:
  • It does NOT replay the full Anthropic message history across questions.
    That would bloat the context window and re-inject raw tool results.
  • It injects a summary: question asked, answer snippet, tools used.
    The model gets enough context to understand references like "which of those"
    without needing to re-read the full previous research.

Usage:
    memory = ConversationMemory()
    memory.add_user_message("What are the top AI frameworks?")
    memory.add_agent_response(response, tools_used=["web_search"])
    summary = memory.get_context_summary()   # injected into next question
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

from agent.models import AgentResponse


@dataclass
class ConversationTurn:
    """A single turn in the session history.

    Attributes:
        role:       "user" or "assistant".
        content:    The text of the message.  For assistant turns this is the
                    answer text; for user turns it is the raw question.
        timestamp:  UTC time the turn was created.
        response:   The full AgentResponse (assistant turns only).
        tools_used: Names of tools that were called during this turn (assistant
                    turns only).  Stored as plain strings for easy formatting.
    """

    role: str
    content: str
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    response: AgentResponse | None = None
    tools_used: list[str] = field(default_factory=list)


class ConversationMemory:
    """Stores conversation turns and produces context summaries for the agent.

    One instance lives on the ResearchAgent and persists across calls to run().
    The context summary returned by get_context_summary() is prepended to new
    questions so the model can refer back to prior findings.

    Usage:
        memory = ConversationMemory()
        memory.add_user_message("What AI frameworks exist?")
        memory.add_agent_response(response, tools_used=["web_search"])
        ctx = memory.get_context_summary()
        # -> "── Previous conversation ──\nTurn 1:\n  Q: ..."
    """

    # Maximum characters of an answer to include in the summary per turn.
    # Enough for the model to recall the gist without eating the context budget.
    _ANSWER_PREVIEW_CHARS: int = 400

    def __init__(self) -> None:
        self._turns: list[ConversationTurn] = []

    # ── Write ──────────────────────────────────────────────────────────────────

    def add_user_message(self, message: str) -> None:
        """Record a user question as a new turn."""
        self._turns.append(ConversationTurn(role="user", content=message))

    def add_agent_response(
        self,
        response: AgentResponse,
        tools_used: list[str] | None = None,
    ) -> None:
        """Record the agent's answer, including which tools were used."""
        self._turns.append(
            ConversationTurn(
                role="assistant",
                content=response.answer,
                response=response,
                tools_used=tools_used or [],
            )
        )

    # ── Read ───────────────────────────────────────────────────────────────────

    def get_context_summary(self, max_turns: int = 5) -> str:
        """Return a concise multi-line summary of the last N question-answer pairs.

        Pairs are (user turn, assistant turn).  Each pair is formatted as:
            Turn N:
              Q: <question>
              A: <answer preview, up to 400 chars>
              Tools used: <comma-separated tool names>

        Returns an empty string when there are no prior turns, so callers can
        use a simple truthiness check: `if context: prepend_to_question(context)`.

        Args:
            max_turns: Maximum number of Q/A pairs to include.  Older pairs are
                       dropped silently — the most recent N are kept.

        Returns:
            Formatted context string, or "" if the history is empty.
        """
        # Collect complete (user, assistant) pairs from the flat turn list.
        pairs: list[tuple[ConversationTurn, ConversationTurn]] = []
        i = 0
        while i < len(self._turns) - 1:
            if self._turns[i].role == "user" and self._turns[i + 1].role == "assistant":
                pairs.append((self._turns[i], self._turns[i + 1]))
                i += 2
            else:
                i += 1  # skip orphaned turns (shouldn't happen in normal use)

        if not pairs:
            return ""

        recent = pairs[-max_turns:]
        lines: list[str] = ["── Previous conversation ──"]

        for n, (user_turn, assistant_turn) in enumerate(recent, start=1):
            lines.append(f"\nTurn {n}:")
            lines.append(f"  Q: {user_turn.content}")

            # Truncate the answer so this summary doesn't balloon the prompt.
            answer = assistant_turn.content
            if len(answer) > self._ANSWER_PREVIEW_CHARS:
                answer = answer[: self._ANSWER_PREVIEW_CHARS].rstrip() + "…"
            lines.append(f"  A: {answer}")

            if assistant_turn.tools_used:
                lines.append(f"  Tools used: {', '.join(assistant_turn.tools_used)}")

        lines.append("\n── End of previous conversation ──")
        return "\n".join(lines)

    def get_full_history(self) -> list[ConversationTurn]:
        """Return a shallow copy of all stored turns."""
        return list(self._turns)

    def clear(self) -> None:
        """Reset memory — drops all stored turns."""
        self._turns.clear()

    # ── Convenience ────────────────────────────────────────────────────────────

    @property
    def turn_count(self) -> int:
        """Number of complete question-answer pairs stored."""
        return sum(1 for t in self._turns if t.role == "user")
