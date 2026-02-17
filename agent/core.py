"""
agent/core.py – ResearchAgent: the main agentic loop.

This module contains a single public class, ResearchAgent, which is the heart
of the system.  It wires together every other module:

    Config      ──►  API key, model, step limit, verbose flag
    ToolRegistry ──►  tool schemas sent to the API; dispatch on tool_use
    RESEARCH_AGENT_SYSTEM ──► system prompt injected on every API call
    AgentStep / ToolCall / ToolResult  ──►  structured audit trail

The loop pattern
────────────────
The agent loop is a while-style iteration over up to MAX_AGENT_STEPS rounds.
Each round is one call to the Anthropic Messages API plus whatever tool calls
the model requests.  The loop exits in one of three ways:

    1. stop_reason == "end_turn"   (normal) – model has a final answer.
    2. stop_reason != "tool_use"   (abnormal) – unexpected stop, bail out.
    3. Loop counter exhausted      (safety)  – max_steps reached.

Message protocol
────────────────
The conversation is a flat list of alternating user/assistant messages.
Tool interactions follow the Anthropic multi-turn tool-use pattern:

    [user]      original question
    [assistant] text blocks + tool_use blocks   ← model's Plan+Act
    [user]      tool_result blocks              ← Observe
    [assistant] text blocks + tool_use blocks   ← next Plan+Act (or end_turn)
    [user]      tool_result blocks
    ...
    [assistant] final text answer               ← Synthesize

Passing response.content (list of SDK content-block objects) directly back
as the assistant message content is the canonical approach shown in Anthropic's
tool-use documentation — the SDK handles serialisation internally.
"""

from __future__ import annotations

import anthropic
from rich.console import Console
from rich.panel import Panel
from rich.rule import Rule

from agent.memory import ConversationMemory
from agent.models import AgentResponse, AgentStep, ToolCall, ToolName, ToolResult
from agent.prompts import PLANNING_PROMPT, RESEARCH_AGENT_SYSTEM
from agent.tools import ToolRegistry
from config import Config


class ResearchAgent:
    """Agentic research assistant powered by the Anthropic Messages API.

    Implements the Plan → Act → Observe → Reflect loop: the model plans its
    research, calls tools to gather evidence, reads the results, and keeps
    iterating until it has enough information to produce a final answer.

    Usage:
        agent = ResearchAgent()
        response = agent.run("What are the top AI chip suppliers in 2025?")
        print(response.answer)
    """

    # Number of output tokens to request per API call.
    # 4096 is generous for most research steps; raise if synthesis is truncated.
    MAX_TOKENS: int = 4096

    # Characters of a tool result to preview in verbose output.
    # Full results are always sent to the model; this only affects what is
    # printed to the console.
    RESULT_PREVIEW_CHARS: int = 280

    def __init__(self, verbose: bool | None = None) -> None:
        """Initialise the agent from environment configuration.

        Args:
            verbose: Override for console output.  Pass True to force verbose
                     output, False to suppress it, or None (default) to use
                     the VERBOSE setting from .env / Config.
        """
        cfg = Config.load()

        self.client = anthropic.Anthropic(api_key=cfg.anthropic_api_key)
        self.model: str = cfg.default_model
        self.max_steps: int = cfg.max_agent_steps
        self.verbose: bool = cfg.verbose if verbose is None else verbose

        # Fresh ToolRegistry per agent instance so the execution log is
        # isolated to one run (important if ResearchAgent is reused in tests).
        # Pass self.client so document_analyzer can make its own LLM sub-calls.
        self.tools = ToolRegistry(anthropic_client=self.client)

        # ConversationMemory persists across run() calls so the agent can refer
        # back to prior questions and findings within an interactive session.
        self.memory = ConversationMemory()

        # Single console shared across all verbose output so colour themes
        # and width detection are consistent.
        self._console = Console()

    # ── Public API ──────────────────────────────────────────────────────────────

    def run(self, question: str) -> AgentResponse:
        """Research a question and return a structured answer.

        Runs the agent loop: calls the LLM, dispatches tool calls, feeds
        results back, and repeats until the model signals it is done or the
        step ceiling is hit.

        Args:
            question: The business question to research.

        Returns:
            AgentResponse with the synthesised answer.  On step-limit
            exhaustion, returns a low-confidence response explaining the
            situation rather than raising an exception.
        """
        if self.verbose:
            self._console.print(
                Panel(
                    f"[bold]{question}[/bold]",
                    title="[bold cyan] Research Question [/bold cyan]",
                    border_style="cyan",
                    padding=(1, 2),
                )
            )

        # ── Memory: record question & build contextual prompt ─────────────────
        # Store the raw question before doing anything else.
        self.memory.add_user_message(question)

        # Reset the ToolRegistry on each run() so stats and logs are isolated
        # per question even when the same ResearchAgent instance is reused.
        self.tools = ToolRegistry(anthropic_client=self.client)

        # If there are prior turns, prepend a summary so the model can refer
        # to earlier findings when answering follow-up questions.
        context = self.memory.get_context_summary()
        contextual_question = (
            f"Previous conversation context:\n{context}\n\nNew question: {question}"
            if context else question
        )

        # ── Tracking state ────────────────────────────────────────────────────
        steps: list[AgentStep] = []
        total_tool_calls: int = 0

        # ── Planning phase ────────────────────────────────────────────────────
        # Make a single no-tool LLM call to produce a research plan before
        # entering the main loop.  This gives the model a chance to decompose
        # the question and budget its steps upfront, which dramatically reduces
        # redundant searches and step exhaustion on complex questions.
        # Pass contextual_question to the planner so it can factor in prior
        # findings when decomposing a follow-up question.
        plan = self._plan_research(contextual_question)

        if self.verbose:
            self._console.print(
                Panel(
                    plan,
                    title="[bold yellow] Research Plan [/bold yellow]",
                    border_style="yellow",
                    padding=(1, 2),
                )
            )

        # Build the enriched opening user message that carries the plan into
        # the main loop so the model executes it rather than re-planning.
        enriched_prompt = (
            f"Here is my research question and the plan I should follow:\n\n"
            f"Question: {contextual_question}\n\n"
            f"Research Plan:\n{plan}\n\n"
            f"Now execute this plan efficiently. Combine related searches where "
            f"possible. You have a maximum of {self.max_steps} steps, so be "
            f"strategic. Do not re-plan — go straight to executing the tool calls "
            f"in the order listed above."
        )

        # ── Initial conversation ──────────────────────────────────────────────
        messages: list[dict] = [{"role": "user", "content": enriched_prompt}]

        # ── Main loop ─────────────────────────────────────────────────────────
        for iteration in range(1, self.max_steps + 1):

            if self.verbose:
                self._console.print(
                    Rule(f"[bold dim]Step {iteration} / {self.max_steps}[/bold dim]",
                         style="dim")
                )

            response = self._call_llm(messages)

            # ── Branch on what the model decided to do ────────────────────────
            if response.stop_reason == "tool_use":
                # Model wants to use one or more tools — execute them and loop.
                n = self._handle_tool_use(response, messages, steps)
                total_tool_calls += n

            elif response.stop_reason == "end_turn":
                # Model is done — extract the final text answer and return.
                answer = self._extract_text(response)

                if self.verbose:
                    self._console.print(
                        Panel(
                            answer,
                            title="[bold green] Final Answer [/bold green]",
                            border_style="green",
                            padding=(1, 2),
                        )
                    )
                    stats = self.tools.get_stats()
                    retry_note = (
                        f"  · [yellow]{stats['total_retries']} retry(ies)[/yellow]"
                        if stats["total_retries"] else ""
                    )
                    failure_note = (
                        f"  · [red]{stats['total_failures']} failure(s)[/red]"
                        if stats["total_failures"] else ""
                    )
                    self._console.print(
                        f"[dim]Completed in {len(steps)} step(s) · "
                        f"{total_tool_calls} tool call(s)"
                        f"{retry_note}{failure_note}[/dim]\n"
                    )

                result = AgentResponse(question=question, answer=answer, steps=steps)
                tools_used = [
                    name for name, c in self.tools.get_stats()["per_tool"].items()
                    if c["calls"] > 0
                ]
                self.memory.add_agent_response(result, tools_used=tools_used)
                return result

            else:
                # Unexpected stop reason (max_tokens, stop_sequence, …).
                # Don't silently swallow it — surface it in verbose mode and
                # break so we fall through to the exhaustion response below.
                if self.verbose:
                    self._console.print(
                        f"[yellow]⚠  Unexpected stop_reason "
                        f"{response.stop_reason!r} — ending loop.[/yellow]"
                    )
                break

        # ── Loop exhausted (max_steps reached or unexpected break) ────────────
        if self.verbose:
            stats = self.tools.get_stats()
            per_tool_summary = "  ".join(
                f"{tool}: {counts['calls']} call(s)"
                + (f", {counts['retries']} retry(ies)" if counts["retries"] else "")
                + (f", [red]{counts['failures']} failure(s)[/red]" if counts["failures"] else "")
                for tool, counts in stats["per_tool"].items()
                if counts["calls"] > 0
            )
            self._console.print(
                f"[bold red]✗  Agent loop ended after {self.max_steps} step(s) "
                f"without a final answer.[/bold red]\n"
                f"[dim]Tool stats — {per_tool_summary}[/dim]\n"
            )

        exhaustion_result = AgentResponse(
            question=question,
            answer=(
                f"Research incomplete: the agent exhausted its {self.max_steps}-step "
                f"budget ({total_tool_calls} tool call(s) made) without reaching a "
                f"final answer. To resolve this, either increase MAX_AGENT_STEPS in "
                f"your .env file or narrow the scope of the question so it requires "
                f"fewer research steps."
            ),
            steps=steps,
        )
        tools_used = [
            name for name, c in self.tools.get_stats()["per_tool"].items()
            if c["calls"] > 0
        ]
        self.memory.add_agent_response(exhaustion_result, tools_used=tools_used)
        return exhaustion_result

    # ── Private helpers ─────────────────────────────────────────────────────────

    def _plan_research(self, question: str) -> str:
        """Run a single no-tool LLM call to produce a structured research plan.

        Uses PLANNING_PROMPT (with {question} and {max_steps} filled in) as
        the user message.  Tools are deliberately omitted so the model cannot
        start executing work during the planning call — it can only think.

        Args:
            question: The original research question from the user.

        Returns:
            The model's plan as a plain string.  On any API error the method
            falls back to a minimal default plan so the main loop can still
            run without crashing.
        """
        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=1024,  # plans don't need to be long
                system=RESEARCH_AGENT_SYSTEM,
                # No `tools=` parameter — planning is pure reasoning
                messages=[
                    {
                        "role": "user",
                        "content": PLANNING_PROMPT.format(
                            question=question,
                            max_steps=self.max_steps,
                        ),
                    }
                ],
            )
            return self._extract_text(response) or "(no plan generated)"
        except Exception as exc:  # noqa: BLE001
            # Non-fatal: log and return a minimal fallback plan so the main
            # loop can still execute without the plan context.
            if self.verbose:
                self._console.print(
                    f"[yellow]⚠  Planning call failed ({exc}). "
                    f"Proceeding without a pre-built plan.[/yellow]"
                )
            return (
                "1. Search for current data on the question topic.\n"
                "2. Analyse and synthesise findings into a final answer."
            )

    def _call_llm(self, messages: list[dict]) -> anthropic.types.Message:
        """Call the Anthropic Messages API with the current conversation state.

        Passes the full message history, the system prompt, and all available
        tool schemas on every call so the model always has complete context.

        Args:
            messages: The full conversation history so far.

        Returns:
            The raw Anthropic Message response object.

        Raises:
            anthropic.APIError: Propagated directly — callers handle API errors.
        """
        return self.client.messages.create(
            model=self.model,
            max_tokens=self.MAX_TOKENS,
            system=RESEARCH_AGENT_SYSTEM,
            tools=self.tools.get_definitions(),
            messages=messages,
        )

    def _handle_tool_use(
        self,
        response: anthropic.types.Message,
        messages: list[dict],
        steps: list[AgentStep],
    ) -> int:
        """Execute all tool calls in a tool_use response.

        Workflow:
            1. Separate the response content into text blocks (the model's
               chain-of-thought) and tool_use blocks (the calls to dispatch).
            2. Append the full assistant message to the conversation so the
               model retains its own reasoning on the next turn.
            3. Execute each tool call via ToolRegistry.execute() — which never
               raises, always returning ToolResult(success=True|False).
            4. Build tool_result content blocks and append them as a user
               message so the model can read results on the next iteration.
            5. Record an AgentStep for the audit log.

        Args:
            response: The API response whose stop_reason is "tool_use".
            messages: The conversation list, mutated in-place.
            steps:    The step audit log, mutated in-place.

        Returns:
            The number of tool calls executed in this step.
        """
        # ── Separate block types ───────────────────────────────────────────────
        text_blocks = [b for b in response.content if b.type == "text"]
        tool_use_blocks = [b for b in response.content if b.type == "tool_use"]

        # Combine all text blocks into the step's "thought" (chain-of-thought).
        thought = "\n\n".join(b.text for b in text_blocks).strip()
        if not thought:
            thought = "(no explicit reasoning in this step)"

        # ── Display the model's reasoning ──────────────────────────────────────
        if self.verbose and text_blocks:
            self._console.print()
            self._console.print("[bold]Reasoning:[/bold]")
            for block in text_blocks:
                # Indent each line of the thought for readability
                for line in block.text.splitlines():
                    self._console.print(f"  {line}")
            self._console.print()

        # ── Add the full assistant message to the conversation ─────────────────
        # Passing response.content (list of SDK content-block objects) directly
        # is the Anthropic-documented approach — the SDK serialises it correctly.
        messages.append({"role": "assistant", "content": response.content})

        # ── Execute each tool call ─────────────────────────────────────────────
        tool_calls_log: list[ToolCall] = []
        tool_results_log: list[ToolResult] = []
        tool_result_blocks: list[dict] = []

        for tu in tool_use_blocks:

            # Verbose: announce the call before it happens
            if self.verbose:
                self._console.print(
                    f"  [bold cyan]→[/bold cyan] [cyan]{tu.name}[/cyan]  "
                    f"[dim]{tu.input}[/dim]"
                )

            # Execute — ToolRegistry never raises, always returns ToolResult
            tool_result: ToolResult = self.tools.execute(tu.name, tu.input)

            # Map the raw string name back to a ToolName enum for the audit log.
            # If the model hallucinated an unknown tool name, ToolRegistry has
            # already returned success=False; we use a sentinel here so the
            # ToolCall model can still be constructed.
            try:
                tool_name_enum = ToolName(tu.name)
            except ValueError:
                tool_name_enum = ToolName.web_search  # sentinel — won't succeed

            tool_calls_log.append(
                ToolCall(
                    tool_name=tool_name_enum,
                    arguments=dict(tu.input),
                    # The full thought is the reasoning for every tool in this
                    # step — the model writes one block of reasoning then issues
                    # all its tool calls for that step together.
                    reasoning=thought,
                )
            )
            tool_results_log.append(tool_result)

            # Verbose: show outcome
            if self.verbose:
                if tool_result.success:
                    preview = tool_result.result[: self.RESULT_PREVIEW_CHARS]
                    truncated = len(tool_result.result) > self.RESULT_PREVIEW_CHARS
                    suffix = "…" if truncated else ""
                    self._console.print(
                        f"  [green]✓[/green] "
                        f"[dim]({tool_result.execution_time_ms:.1f} ms)[/dim]"
                    )
                    for line in (preview + suffix).splitlines():
                        self._console.print(f"    [dim]{line}[/dim]")
                else:
                    self._console.print(
                        f"  [red]✗[/red] {tool_result.error}"
                    )
                self._console.print()

            # Build the tool_result content block for the next user message.
            # is_error=True tells the model the tool failed so it can retry or
            # try an alternative approach — it's important for the loop to work.
            tool_result_blocks.append(
                {
                    "type": "tool_result",
                    "tool_use_id": tu.id,
                    "content": (
                        tool_result.result
                        if tool_result.success
                        else (tool_result.error or "Tool execution failed")
                    ),
                    "is_error": not tool_result.success,
                }
            )

        # ── Add tool results as the next user message ──────────────────────────
        messages.append({"role": "user", "content": tool_result_blocks})

        # ── Record the step in the audit log ───────────────────────────────────
        steps.append(
            AgentStep(
                step_number=len(steps) + 1,
                thought=thought,
                tool_calls=tool_calls_log,
                tool_results=tool_results_log,
            )
        )

        return len(tool_use_blocks)

    @staticmethod
    def _extract_text(response: anthropic.types.Message) -> str:
        """Extract and concatenate all text blocks from an API response.

        Used when stop_reason == "end_turn" to pull the model's final answer
        out of the response content.

        Args:
            response: An API response, typically with stop_reason "end_turn".

        Returns:
            The joined text of all TextBlocks, or a fallback string if the
            response contained no text (which should not happen on end_turn
            but is handled defensively).
        """
        parts = [b.text for b in response.content if b.type == "text"]
        return "\n\n".join(parts).strip() or "(model returned no text)"
