"""
agent/dashboard.py – Observability dashboard and report export for agent runs.

Two public functions:

    display_execution_report(response)
        Renders a comprehensive post-run rich report to the console:
          • Header panel   – question + answer preview
          • Confidence     – colored progress bar (red / yellow / green)
          • Step trace     – thought, tool calls, success/failure, timing
          • Stats table    – total steps, tool calls, execution time, breakdown
          • Sources list   – URLs extracted from the answer
          • Limitations    – caveats section parsed from the answer

    export_report(response, filepath)
        Writes two files:
          • <filepath>      – full structured JSON (pretty-printed)
          • <filepath>.md   – human-readable Markdown version
        Prints the paths of the saved files.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table

from agent.models import AgentResponse

console = Console()


# ═══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def _parse_confidence(answer: str) -> float | None:
    """Extract a 0–1 confidence value from answer text, best-effort."""
    # Pattern 1: decimal near the word "confidence"
    m = re.search(r"confidence[^0-9]*?(0\.\d+|1\.0)", answer, re.IGNORECASE)
    if m:
        try:
            return float(m.group(1))
        except ValueError:
            pass

    # Pattern 2: bare decimal at the start of a line
    for line in answer.splitlines():
        lm = re.match(r"^\s*(0\.\d+|1\.0)\b", line.strip())
        if lm:
            try:
                candidate = float(lm.group(1))
                if 0.0 <= candidate <= 1.0:
                    return candidate
            except ValueError:
                pass

    return None


def _confidence_bar_rich(value: float) -> str:
    """Return a rich-markup colored confidence bar string."""
    filled = int(round(value * 10))
    bar = "█" * filled + "░" * (10 - filled)
    if value < 0.4:
        color = "red"
    elif value < 0.7:
        color = "yellow"
    else:
        color = "green"
    return f"[{color}]{bar}[/{color}]  {value:.2f}"


def _confidence_bar_plain(value: float) -> str:
    """Return a plain-text confidence bar (for Markdown export)."""
    filled = int(round(value * 10))
    bar = "█" * filled + "░" * (10 - filled)
    label = "High" if value >= 0.7 else ("Medium" if value >= 0.4 else "Low")
    return f"{bar}  {value:.2f}  ({label})"


def _parse_sources(answer: str) -> list[str]:
    """Extract and deduplicate URLs mentioned in the answer text."""
    urls = re.findall(r"https?://[^\s\)\]\"\,]+", answer)
    return list(dict.fromkeys(urls))  # deduplicate, preserve insertion order


def _parse_limitations(answer: str) -> list[str]:
    """Extract caveats/limitations from a structured CAVEATS section, if present."""
    caveats_match = re.search(
        r"CAVEATS(?:\s+AND\s+LIMITATIONS)?[^\n]*\n[━─═\-]+\s*(.*?)(?:[━─═]{3,}|$)",
        answer,
        re.DOTALL | re.IGNORECASE,
    )
    if caveats_match:
        raw = caveats_match.group(1).strip()
        lines = [
            line.strip().lstrip("•·-*").strip()
            for line in raw.splitlines()
            if line.strip()
            and not line.strip().startswith("Do not")
            and not line.strip().startswith("List")
        ]
        return [c for c in lines if c][:5]
    return []


def _all_tool_results(response: AgentResponse):
    """Flatten all ToolResult objects from every step."""
    return [result for step in response.steps for result in step.tool_results]


# ═══════════════════════════════════════════════════════════════════════════════
# DISPLAY
# ═══════════════════════════════════════════════════════════════════════════════

def display_execution_report(response: AgentResponse) -> None:
    """Render a comprehensive post-run observability report to the console.

    Displays:
        1. Header panel  – question + answer preview (first 600 chars)
        2. Confidence    – colored bar derived from the answer text
        3. Step trace    – thought, tool calls, success/failure, and timing
        4. Stats table   – steps, tool calls, execution time, tools breakdown
        5. Sources list  – URLs extracted from the answer
        6. Limitations   – caveats section, if found in the answer

    Args:
        response: The AgentResponse returned by ResearchAgent.run().
    """
    console.print()
    console.print(Rule("[bold cyan] Execution Report [/bold cyan]", style="cyan"))
    console.print()

    # ── 1. Header panel ────────────────────────────────────────────────────────
    answer_preview = response.answer
    truncated = len(answer_preview) > 600
    if truncated:
        answer_preview = answer_preview[:600].rstrip() + "…"

    console.print(
        Panel(
            f"[bold dim]Question:[/bold dim] {response.question}\n\n"
            f"[bold dim]Answer:[/bold dim]\n{answer_preview}",
            title="[bold cyan] Summary [/bold cyan]",
            border_style="cyan",
            padding=(1, 2),
        )
    )

    # ── 2. Confidence meter ────────────────────────────────────────────────────
    confidence_val = _parse_confidence(response.answer)
    console.print()
    if confidence_val is not None:
        console.print(
            f"[bold]Confidence:[/bold]  {_confidence_bar_rich(confidence_val)}"
        )
    else:
        console.print(
            "[bold]Confidence:[/bold]  [dim]N/A (not found in answer)[/dim]"
        )
    console.print()

    # ── 3. Step-by-step trace ─────────────────────────────────────────────────
    if response.steps:
        console.print(Rule("[bold dim] Step-by-Step Trace [/bold dim]", style="dim"))
        console.print()

        for step in response.steps:
            ts = step.timestamp.strftime("%H:%M:%S UTC")
            console.print(
                f"[bold cyan]Step {step.step_number}[/bold cyan]  [dim]{ts}[/dim]"
            )

            # Truncate the thought so the report stays scannable
            thought_preview = step.thought
            if len(thought_preview) > 280:
                thought_preview = thought_preview[:280].rstrip() + "…"
            console.print(f"  [dim italic]Thought:[/dim italic] {thought_preview}")

            for call, result in zip(step.tool_calls, step.tool_results):
                status = "[green]✓[/green]" if result.success else "[red]✗[/red]"
                args_str = str(call.arguments)
                args_preview = args_str if len(args_str) <= 90 else args_str[:90] + "…"
                console.print(
                    f"  {status} [cyan]{call.tool_name.value}[/cyan]  "
                    f"[dim]{args_preview}[/dim]  "
                    f"[dim]({result.execution_time_ms:.0f} ms)[/dim]"
                )
                if not result.success and result.error:
                    console.print(f"      [red]Error: {result.error}[/red]")

            console.print()
    else:
        console.print(
            "[dim]No step trace recorded — the model produced its answer "
            "during the planning phase without entering the main tool loop.[/dim]"
        )
        console.print()

    # ── 4. Summary stats table ────────────────────────────────────────────────
    all_results = _all_tool_results(response)
    total_steps = len(response.steps)
    total_tool_calls = len(all_results)
    total_time_ms = sum(r.execution_time_ms for r in all_results)

    tools_breakdown: dict[str, int] = {}
    for r in all_results:
        key = r.tool_name.value
        tools_breakdown[key] = tools_breakdown.get(key, 0) + 1

    table = Table(
        title="[bold]Run Statistics[/bold]",
        box=box.ROUNDED,
        border_style="dim",
        show_header=True,
        header_style="bold dim",
        padding=(0, 1),
    )
    table.add_column("Metric", style="bold", min_width=20, no_wrap=True)
    table.add_column("Value", style="cyan")

    table.add_row("Steps taken", str(total_steps))
    table.add_row("Tool calls", str(total_tool_calls))
    table.add_row(
        "Total tool time",
        f"{total_time_ms:.0f} ms" if total_tool_calls else "N/A",
    )
    tools_str = (
        "  ".join(f"{k} ×{v}" for k, v in tools_breakdown.items())
        if tools_breakdown
        else "None"
    )
    table.add_row("Tools breakdown", tools_str)

    console.print(table)
    console.print()

    # ── 5. Sources ────────────────────────────────────────────────────────────
    sources = _parse_sources(response.answer)
    if sources:
        console.print("[bold dim]Sources:[/bold dim]")
        for url in sources[:10]:
            console.print(f"  [blue]•[/blue] [blue]{url}[/blue]")
        console.print()

    # ── 6. Limitations ────────────────────────────────────────────────────────
    limitations = _parse_limitations(response.answer)
    if limitations:
        console.print("[bold yellow]⚠  Limitations & Caveats:[/bold yellow]")
        for lim in limitations:
            console.print(f"  [yellow]•[/yellow] {lim}")
        console.print()

    console.print(Rule(style="dim"))
    console.print()


# ═══════════════════════════════════════════════════════════════════════════════
# EXPORT
# ═══════════════════════════════════════════════════════════════════════════════

def export_report(
    response: AgentResponse,
    filepath: str = "report.json",
) -> None:
    """Export the agent response as a JSON file and a Markdown file.

    JSON file  (<filepath>):
        Full Pydantic model dump including all steps, tool calls, and results,
        enriched with a ``_meta`` block containing computed fields (confidence,
        source URLs, step counts).

    Markdown file (<filepath with .md extension>):
        Human-readable version: question, full answer, step trace, stats,
        sources, and limitations — formatted for easy sharing or archiving.

    Args:
        response: The AgentResponse to export.
        filepath: Destination path for the JSON file.  The Markdown file is
                  written to the same path with the extension replaced by .md.
                  Defaults to "report.json" in the current working directory.
    """
    json_path = Path(filepath)
    md_path = json_path.with_suffix(".md")
    exported_at = datetime.now(timezone.utc)

    # ── Pre-compute shared values ─────────────────────────────────────────────
    confidence_val = _parse_confidence(response.answer)
    sources = _parse_sources(response.answer)
    limitations = _parse_limitations(response.answer)
    all_results = _all_tool_results(response)
    total_tool_calls = len(all_results)
    total_time_ms = sum(r.execution_time_ms for r in all_results)

    tools_breakdown: dict[str, int] = {}
    for r in all_results:
        key = r.tool_name.value
        tools_breakdown[key] = tools_breakdown.get(key, 0) + 1

    # ── JSON export ────────────────────────────────────────────────────────────
    data = response.model_dump(mode="json")
    data["_meta"] = {
        "exported_at": exported_at.isoformat(),
        "confidence": confidence_val,
        "total_steps": len(response.steps),
        "total_tool_calls": total_tool_calls,
        "total_tool_time_ms": round(total_time_ms, 1),
        "tools_breakdown": tools_breakdown,
        "sources": sources,
        "limitations": limitations,
    }
    json_path.write_text(
        json.dumps(data, indent=2, default=str),
        encoding="utf-8",
    )

    # ── Markdown export ────────────────────────────────────────────────────────
    ts_str = exported_at.strftime("%Y-%m-%d %H:%M UTC")
    conf_str = (
        _confidence_bar_plain(confidence_val)
        if confidence_val is not None
        else "N/A"
    )

    md_lines: list[str] = [
        "# Research Report",
        "",
        f"*Exported: {ts_str}*",
        "",
        "---",
        "",
        "## Question",
        "",
        response.question,
        "",
        "## Answer",
        "",
        response.answer,
        "",
        "---",
        "",
        "## Run Metadata",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Confidence | `{conf_str}` |",
        f"| Steps taken | {len(response.steps)} |",
        f"| Total tool calls | {total_tool_calls} |",
        f"| Total tool time | {total_time_ms:.0f} ms |",
        f"| Tools used | {', '.join(f'{k} ×{v}' for k, v in tools_breakdown.items()) or 'None'} |",
        "",
    ]

    # Step trace
    if response.steps:
        md_lines += ["## Step-by-Step Trace", ""]
        for step in response.steps:
            ts = step.timestamp.strftime("%H:%M:%S UTC")
            md_lines.append(f"### Step {step.step_number}  _{ts}_")
            md_lines.append("")
            md_lines.append(f"**Thought:** {step.thought}")
            md_lines.append("")

            if step.tool_calls:
                md_lines.append("**Tool Calls:**")
                md_lines.append("")
                for call, result in zip(step.tool_calls, step.tool_results):
                    status_icon = "✓" if result.success else "✗"
                    args_str = json.dumps(call.arguments, ensure_ascii=False)
                    md_lines.append(
                        f"- {status_icon} `{call.tool_name.value}`"
                        f" · {args_str}"
                        f" · {result.execution_time_ms:.0f} ms"
                    )
                    if not result.success and result.error:
                        md_lines.append(f"  - **Error:** {result.error}")
                md_lines.append("")

    # Sources
    if sources:
        md_lines += ["## Sources", ""]
        for url in sources:
            md_lines.append(f"- {url}")
        md_lines.append("")

    # Limitations
    if limitations:
        md_lines += ["## Limitations & Caveats", ""]
        for lim in limitations:
            md_lines.append(f"- {lim}")
        md_lines.append("")

    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    # ── Confirmation ──────────────────────────────────────────────────────────
    console.print()
    console.print(
        f"[green]✓[/green] Report exported to:"
        f"\n  JSON → [cyan]{json_path.resolve()}[/cyan]"
        f"\n  MD   → [cyan]{md_path.resolve()}[/cyan]"
    )
    console.print()
