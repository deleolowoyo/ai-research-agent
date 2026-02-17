"""
main.py – CLI entry point for the AI Research Agent.

Two modes:
    Demo mode (default)    – Runs a single hard-coded business question and
                             prints the full verbose agent trace plus a summary
                             and execution report.
    Interactive mode       – Prompts the user for questions in a loop until
                             they type 'quit', 'exit', or 'q'.

Interactive commands:
    help    – Show available commands.
    export  – Export the last response to JSON + Markdown files.
    quit    – Exit the session (also: exit, q, bye).

Usage:
    python main.py                    # demo mode
    python main.py --interactive      # interactive mode
"""

from __future__ import annotations

import re
import shutil
import sys
from pathlib import Path

from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table

from agent import AgentResponse, ResearchAgent
from agent.dashboard import display_execution_report, export_report
from config import Config

# ── Module-level console ───────────────────────────────────────────────────────
console = Console()

# ── Demo question ──────────────────────────────────────────────────────────────
DEMO_QUESTION: str = (
    "What is the current state of the AI agent market? "
    "Who are the key players and what are the main trends for 2025?"
)

# ── Banner art ─────────────────────────────────────────────────────────────────
_BANNER = """\
[bold cyan]╔═══════════════════════════════════════════╗[/bold cyan]
[bold cyan]║[/bold cyan]  [bold white]AI Research Agent[/bold white]                         [bold cyan]║[/bold cyan]
[bold cyan]║[/bold cyan]  [dim]Plan → Act → Observe → Reflect[/dim]          [bold cyan]║[/bold cyan]
[bold cyan]╚═══════════════════════════════════════════╝[/bold cyan]"""

# ── Help text ──────────────────────────────────────────────────────────────────
_HELP_TEXT = (
    "[bold]Available commands:[/bold]\n\n"
    "  [cyan]help[/cyan]    Show this help message.\n"
    "  [cyan]export[/cyan]  Export the last response to [dim]report.json[/dim] "
    "and [dim]report.md[/dim].\n"
    "  [cyan]quit[/cyan]    Exit the session "
    "[dim](also: exit, q, bye)[/dim].\n\n"
    "[dim]Any other input is treated as a research question.[/dim]"
)


# ═══════════════════════════════════════════════════════════════════════════════
# ENV CHECK
# ═══════════════════════════════════════════════════════════════════════════════

def _check_env() -> None:
    """Ensure .env exists and ANTHROPIC_API_KEY is configured.

    - If .env is missing, copies .env.example and exits with instructions.
    - If the key is still the placeholder value, warns and exits.
    - Prints a summary of config warnings (missing key, bad model, etc.)
      and continues — warnings are non-fatal.
    """
    root = Path(__file__).parent
    env_path = root / ".env"
    example_path = root / ".env.example"

    # ── .env missing → copy template and stop ─────────────────────────────────
    if not env_path.exists():
        if example_path.exists():
            shutil.copy(example_path, env_path)
            console.print(
                Panel(
                    "[yellow]⚠  .env was not found — it has been created from "
                    ".env.example.[/yellow]\n\n"
                    "[bold]Action required:[/bold] Open [cyan].env[/cyan] and "
                    "replace [cyan]your_api_key_here[/cyan] with your real "
                    "Anthropic API key, then re-run.",
                    title="[yellow] Configuration Needed [/yellow]",
                    border_style="yellow",
                )
            )
        else:
            console.print(
                "[bold red]Error:[/bold red] Neither .env nor .env.example "
                "found in the project root."
            )
        sys.exit(1)

    # ── Collect non-fatal config warnings ─────────────────────────────────────
    warnings = Config.validate_config()
    if warnings:
        for w in warnings:
            console.print(f"[yellow]⚠  {w}[/yellow]")

    # ── Hard-stop on placeholder key ──────────────────────────────────────────
    cfg = Config.load()
    if cfg.anthropic_api_key in ("", "your_api_key_here"):
        console.print(
            Panel(
                "[red]ANTHROPIC_API_KEY is not set or is still the placeholder "
                "value.[/red]\n\n"
                "Open [cyan].env[/cyan] and set:\n"
                "  [cyan]ANTHROPIC_API_KEY=sk-ant-...[/cyan]",
                title="[red] API Key Required [/red]",
                border_style="red",
            )
        )
        sys.exit(1)


# ═══════════════════════════════════════════════════════════════════════════════
# RESPONSE SUMMARY
# ═══════════════════════════════════════════════════════════════════════════════

def show_response_summary(response: AgentResponse, tool_log: list | None = None) -> None:
    """Render a rich summary table after the agent finishes a run.

    Extracts whatever structured information it can from the AgentResponse
    (the answer text may follow the SYNTHESIS_PROMPT sections) and displays
    it in a formatted table plus a limitations list.

    Args:
        response: The AgentResponse returned by ResearchAgent.run().
        tool_log: Optional list of ToolResult objects from
                  agent.tools.get_execution_log().  Used for tool-call metrics.
    """
    answer = response.answer
    tool_log = tool_log or []

    # ── Parse confidence (best-effort from answer text) ────────────────────────
    confidence_val: float | None = None

    # Pattern 1: "0.7" or "0.75" near the word "confidence"
    m = re.search(r'confidence[^0-9]*?(0\.\d+|1\.0)', answer, re.IGNORECASE)
    if m:
        try:
            confidence_val = float(m.group(1))
        except ValueError:
            pass

    # Pattern 2: a bare decimal on its own line (e.g. "0.8 — Strong evidence…")
    if confidence_val is None:
        for line in answer.splitlines():
            lm = re.match(r'^\s*(0\.\d+|1\.0)\b', line.strip())
            if lm:
                try:
                    candidate = float(lm.group(1))
                    if 0.0 <= candidate <= 1.0:
                        confidence_val = candidate
                        break
                except ValueError:
                    pass

    # Format confidence for display
    if confidence_val is not None:
        filled = int(round(confidence_val * 10))
        bar = "█" * filled + "░" * (10 - filled)
        confidence_display = f"{confidence_val:.2f}  [{bar}]"
    else:
        confidence_display = "N/A (not found in answer)"

    # ── Tool call metrics from execution log ───────────────────────────────────
    total_calls = len(tool_log)
    successful_calls = sum(1 for r in tool_log if r.success)
    failed_calls = total_calls - successful_calls

    # ── Count bullet-point key findings ───────────────────────────────────────
    bullets = re.findall(r"^\s*[•·\-\*]\s+\S", answer, re.MULTILINE)
    findings_count = len(bullets)

    # ── Build metrics table ────────────────────────────────────────────────────
    table = Table(
        title="[bold]Run Summary[/bold]",
        box=box.ROUNDED,
        border_style="dim",
        show_header=True,
        header_style="bold dim",
        padding=(0, 1),
    )
    table.add_column("Metric", style="bold", min_width=18, no_wrap=True)
    table.add_column("Value", style="cyan")

    table.add_row("Confidence", confidence_display)
    table.add_row(
        "Tool calls",
        f"{total_calls} total  "
        f"([green]{successful_calls} ok[/green]"
        f"{f'  [red]{failed_calls} failed[/red]' if failed_calls else ''})",
    )
    table.add_row(
        "Key findings",
        str(findings_count) if findings_count else "N/A",
    )
    table.add_row(
        "Steps taken",
        "[dim]See agent trace above[/dim]",
    )

    console.print()
    console.print(table)

    # ── Parse and list limitations / caveats ──────────────────────────────────
    # Try to find the CAVEATS AND LIMITATIONS section
    caveats_match = re.search(
        r"CAVEATS(?:\s+AND\s+LIMITATIONS)?[^\n]*\n[━─═\-]+\s*(.*?)(?:[━─═]{3,}|$)",
        answer,
        re.DOTALL | re.IGNORECASE,
    )
    if caveats_match:
        raw = caveats_match.group(1).strip()
        caveat_lines = [
            line.strip().lstrip("•·-*").strip()
            for line in raw.splitlines()
            if line.strip() and not line.strip().startswith("Do not")
            and not line.strip().startswith("List")
        ]
        caveat_lines = [c for c in caveat_lines if c]
        if caveat_lines:
            console.print("\n[bold yellow]⚠  Limitations & Caveats:[/bold yellow]")
            for caveat in caveat_lines[:5]:
                console.print(f"  [yellow]•[/yellow] {caveat}")
    console.print()


# ═══════════════════════════════════════════════════════════════════════════════
# DEMO MODE
# ═══════════════════════════════════════════════════════════════════════════════

def run_demo() -> None:
    """Run the agent against the hard-coded demo question and display results."""
    console.print(_BANNER)
    console.print(
        Panel(
            f"[dim]Mode:[/dim] Demo\n"
            f"[dim]Model:[/dim] {Config.load().default_model}\n"
            f"[dim]Max steps:[/dim] {Config.load().max_agent_steps}",
            title="[cyan] Session Config [/cyan]",
            border_style="dim",
            padding=(0, 1),
        )
    )

    agent = ResearchAgent(verbose=True)

    try:
        response = agent.run(DEMO_QUESTION)
    except Exception as exc:
        console.print(f"\n[bold red]Agent error:[/bold red] {exc}")
        sys.exit(2)

    show_response_summary(response, tool_log=agent.tools.get_execution_log())
    display_execution_report(response)


# ═══════════════════════════════════════════════════════════════════════════════
# INTERACTIVE MODE
# ═══════════════════════════════════════════════════════════════════════════════

def run_interactive() -> None:
    """Prompt the user for questions in a loop until they type 'quit'."""
    console.print(_BANNER)
    console.print(
        Panel(
            "[bold]Interactive Research Mode[/bold]\n\n"
            "Type a business question and press [bold cyan]Enter[/bold cyan].\n"
            "Type [bold cyan]help[/bold cyan] for available commands.\n"
            "Type [bold cyan]quit[/bold cyan], [bold cyan]exit[/bold cyan], "
            "or [bold cyan]q[/bold cyan] to exit.",
            title="[cyan] Interactive [/cyan]",
            border_style="cyan",
            padding=(1, 2),
        )
    )

    _QUIT_WORDS = {"quit", "exit", "q", "bye", ""}

    # One agent instance for the whole session so ConversationMemory persists.
    # The ToolRegistry is reset per run() call inside the agent so execution
    # logs and stats remain isolated to each individual question.
    agent = ResearchAgent(verbose=True)
    last_response: AgentResponse | None = None

    while True:
        console.print(Rule(style="dim"))

        # Show memory indicator when there are prior turns in this session.
        if agent.memory.turn_count > 0:
            console.print(
                f"[dim][Memory: {agent.memory.turn_count} previous turn(s) in context][/dim]"
            )

        try:
            question = console.input("[bold cyan]Question ›[/bold cyan] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Session ended.[/dim]")
            break

        cmd = question.lower()

        # ── Built-in commands ────────────────────────────────────────────────
        if cmd in _QUIT_WORDS:
            console.print("[dim]Goodbye.[/dim]")
            break

        if cmd == "help":
            console.print(
                Panel(
                    _HELP_TEXT,
                    title="[cyan] Help [/cyan]",
                    border_style="cyan",
                    padding=(1, 2),
                )
            )
            continue

        if cmd == "export":
            if last_response is None:
                console.print(
                    "[yellow]Nothing to export yet — ask a question first.[/yellow]"
                )
            else:
                export_report(last_response)
            continue

        # ── Research question ────────────────────────────────────────────────
        try:
            response = agent.run(question)
            last_response = response
        except Exception as exc:
            console.print(f"\n[bold red]Agent error:[/bold red] {exc}")
            continue

        show_response_summary(response, tool_log=agent.tools.get_execution_log())
        display_execution_report(response)


# ═══════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    _check_env()

    if "--interactive" in sys.argv:
        run_interactive()
    else:
        run_demo()
