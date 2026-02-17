"""
agent/tools.py – Tool definitions, implementations, and the ToolRegistry.

Organised in three parts:
    Part 1 – TOOL_DEFINITIONS   Anthropic tool-use JSON schemas sent to the API.
    Part 2 – Implementations    Pure functions that do the actual work.
    Part 3 – ToolRegistry       Dispatcher that wraps every call with timing,
                                error handling, argument normalisation, and logging.
"""

from __future__ import annotations

import math
import re
import time
from typing import Callable

import anthropic

from agent.models import ToolName, ToolResult
from config import Config


# ═══════════════════════════════════════════════════════════════════════════════
# PART 1 – TOOL DEFINITIONS  (Anthropic tool-use schema format)
# ═══════════════════════════════════════════════════════════════════════════════

TOOL_DEFINITIONS: list[dict] = [
    {
        "name": ToolName.web_search.value,
        "description": (
            "Search the web for current information: market data, industry news, "
            "competitor activity, recent statistics, product launches, pricing, and "
            "any fact that may have changed since your training cutoff. "
            "Use this tool whenever the question requires up-to-date or real-world data "
            "rather than general knowledge. Prefer specific, targeted queries over broad ones — "
            "one focused search beats three vague ones."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": (
                        "The search query string. Write it like a skilled analyst would type "
                        "into a search engine: include the specific entity, metric, and time "
                        "frame you need. Examples: "
                        "'NVIDIA AI chip market share 2024', "
                        "'Anthropic Series E funding amount 2024', "
                        "'enterprise SaaS churn rate benchmarks 2025'. "
                        "Avoid filler words and vague phrases."
                    ),
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": ToolName.calculator.value,
        "description": (
            "Evaluate a mathematical expression and return the exact numeric result. "
            "ALWAYS use this tool for any arithmetic, percentage, growth-rate, or financial "
            "calculation — never do math in your head or inline in prose, as that risks "
            "silent errors. Supported operations: basic arithmetic (+, -, *, /, **), "
            "parentheses, and common math functions (sqrt, log, sin, cos, round, etc.)."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": (
                        "A valid mathematical expression using Python syntax. "
                        "Examples: '(150 - 120) / 120 * 100' for percentage change, "
                        "'sqrt(2)' for square root, 'log(1000, 10)' for log base-10, "
                        "'round(3.14159, 2)' to round. "
                        "Do NOT include variable names, assignment operators, or "
                        "print statements — the expression must evaluate to a single number."
                    ),
                },
                "description": {
                    "type": "string",
                    "description": (
                        "Optional plain-English label for what this calculation represents, "
                        "e.g. 'YoY revenue growth rate'. Included in the output so the result "
                        "is self-documenting in the step log."
                    ),
                },
            },
            "required": ["expression"],
        },
    },
    {
        "name": ToolName.document_analyzer.value,
        "description": (
            "Perform structured text analysis on a block of content: summarise it, "
            "extract numeric facts, surface risk language, or identify comparison statements. "
            "Use this when you have a passage of text (e.g. an article excerpt, report section, "
            "or tool result) that needs to be processed before you can answer the question."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "text": {
                    "type": "string",
                    "description": "The text to analyse. Can be any length.",
                },
                "analysis_type": {
                    "type": "string",
                    "enum": ["summarize", "extract_facts", "identify_risks", "compare"],
                    "description": (
                        "The type of analysis to run. "
                        "'summarize' — condense the text to its key points. "
                        "'extract_facts' — pull out sentences containing numbers or statistics. "
                        "'identify_risks' — surface sentences containing risk or challenge language. "
                        "'compare' — identify sentences that make comparisons between entities."
                    ),
                },
                "focus_area": {
                    "type": "string",
                    "description": (
                        "Optional hint to narrow the analysis, e.g. 'pricing', 'revenue growth', "
                        "'regulatory risk'. Included in the output header for traceability."
                    ),
                },
            },
            "required": ["text", "analysis_type"],
        },
    },
]


# ═══════════════════════════════════════════════════════════════════════════════
# PART 2 – TOOL IMPLEMENTATIONS
# ═══════════════════════════════════════════════════════════════════════════════

# ── web_search ────────────────────────────────────────────────────────────────

def _format_tavily_results(query: str, results: list[dict]) -> str:
    """Format a Tavily results list into a readable string for the model."""
    if not results:
        return f"[Tavily web search] No results found for: {query!r}"

    lines = [f"[Tavily web search — {len(results)} result(s) for: {query!r}]\n"]
    for i, r in enumerate(results, start=1):
        title = r.get("title", "Untitled")
        url = r.get("url", "")
        content = r.get("content", "").strip()
        # Trim content to keep the context window manageable
        if len(content) > 600:
            content = content[:600] + "…"
        lines.append(f"Result {i} · {url}")
        lines.append(f"Title: {title}")
        lines.append(f"Content: {content}")
        lines.append("")  # blank line between results
    return "\n".join(lines).rstrip()


def execute_web_search(query: str) -> str:
    """Search the web using Tavily if a key is configured, else return simulated results.

    Live path (TAVILY_API_KEY is set):
        Calls TavilyClient.search() with search_depth="basic" and max_results=5.
        Formats the response into a numbered list of title / URL / content snippets.
        Falls back to simulated results if the API call raises any exception.

    Fallback path (no key, or API error):
        Returns keyword-matched simulated results so the agent loop can still
        run end-to-end without a live search dependency.
    """
    cfg = Config.load()

    # ── Live Tavily search ─────────────────────────────────────────────────────
    if cfg.tavily_api_key:
        try:
            from tavily import TavilyClient  # lazy import — only needed on live path
            client = TavilyClient(api_key=cfg.tavily_api_key)
            response = client.search(
                query,
                search_depth="basic",
                max_results=5,
            )
            results = response.get("results", [])
            return _format_tavily_results(query, results)
        except Exception as exc:  # noqa: BLE001
            # Surface the failure clearly so it appears in the verbose trace,
            # then fall through to simulated results.
            fallback_note = (
                f"[Tavily search failed: {type(exc).__name__}: {exc}  "
                "— falling back to simulated results]\n\n"
            )
            return fallback_note + _simulated_web_search(query)

    # ── Simulated fallback ─────────────────────────────────────────────────────
    return _simulated_web_search(query)


def _simulated_web_search(query: str) -> str:
    """Keyword-matched simulated search results (used when Tavily is unavailable)."""
    q = query.lower()

    _MARKET_KEYWORDS = {"market", "revenue", "growth", "valuation", "market cap",
                        "market size", "funding", "ipo", "acquisition", "forecast"}
    _COMPETITOR_KEYWORDS = {"competitor", "competition", "vs ", "versus",
                            "compare", "comparison", "alternative", "rival"}
    _AI_KEYWORDS = {"ai ", "llm", "large language model", "openai", "anthropic",
                    "claude", "gpt", "gemini", "mistral", "nvidia", "chip"}

    if any(kw in q for kw in _MARKET_KEYWORDS):
        return (
            "[SIMULATED WEB SEARCH — swap execute_web_search() for a real API in production]\n\n"
            "Result 1 · grandviewresearch.com\n"
            "Global AI Market Size & Growth Forecast 2024–2030\n"
            "The global AI market was valued at $196.6 billion in 2023 and is projected\n"
            "to grow at a 36.6% CAGR through 2030. Key drivers: cloud adoption, ML\n"
            "investment, and enterprise automation across all major verticals.\n\n"
            "Result 2 · IDC Market Research\n"
            "AI Chip Revenue Report — Full Year 2024\n"
            "AI semiconductor revenue hit $47.3 billion in 2024, up 112% YoY. NVIDIA\n"
            "holds ~80% share of data-centre AI accelerators. AMD's MI300X captured ~8%.\n"
            "Google TPU, AWS Trainium, and Intel Gaudi make up the remainder.\n\n"
            "Result 3 · Gartner\n"
            "Enterprise AI Spending Trends 2024–2026\n"
            "Enterprise AI software and infrastructure spend is forecast to exceed\n"
            "$300 billion by 2026. 65% of organisations reported active AI deployments\n"
            "in 2024, up from 33% in 2022. Generative AI budgets grew 4× in 12 months."
        )

    if any(kw in q for kw in _COMPETITOR_KEYWORDS):
        return (
            "[SIMULATED WEB SEARCH — swap execute_web_search() for a real API in production]\n\n"
            "Result 1 · Reuters Technology\n"
            "Competitive Landscape: AI Foundation Model Providers 2024\n"
            "Anthropic, OpenAI, Google DeepMind, and Meta AI dominate. OpenAI leads in\n"
            "enterprise API revenue (~$3.4B ARR). Anthropic's Claude scores highest on\n"
            "safety benchmarks. Google Gemini benefits from Workspace integration.\n"
            "Meta's Llama models lead open-source deployments.\n\n"
            "Result 2 · LMSYS Chatbot Arena (independent benchmark)\n"
            "LLM Comparison: Claude vs GPT-4o vs Gemini — Q4 2024\n"
            "Coding tasks: Claude 3.5 Sonnet and GPT-4o statistically tied at #1.\n"
            "Long-context reasoning: Claude leads (200K token window vs GPT-4o 128K).\n"
            "Multimodal image tasks: GPT-4o and Gemini 1.5 Pro ahead of Claude.\n"
            "Pricing: Claude Sonnet $3/$15 per M tokens in/out · GPT-4o $5/$15 · Gemini $3.5/$10.50.\n\n"
            "Result 3 · Forrester Research\n"
            "Enterprise AI Vendor Selection Guide 2024\n"
            "Top differentiators: context window size, safety/compliance certs, VPC\n"
            "deployment options, fine-tuning capabilities, and TCO at scale."
        )

    if any(kw in q for kw in _AI_KEYWORDS):
        return (
            "[SIMULATED WEB SEARCH — swap execute_web_search() for a real API in production]\n\n"
            f"Result 1 · techcrunch.com  (query: \"{query}\")\n"
            "The AI landscape continues rapid evolution in early 2025. Key themes:\n"
            "multimodal capabilities, extended context windows, agentic frameworks,\n"
            "and the shift from experimentation to production-grade deployments.\n\n"
            "Result 2 · venturebeat.com\n"
            "Enterprise AI adoption accelerated in 2024 with >65% of Fortune 500\n"
            "companies reporting at least one production AI system. Total AI-related\n"
            "capex across hyperscalers (AWS, Azure, GCP) exceeded $200B in 2024.\n\n"
            "Result 3 · nature.com / arxiv.org\n"
            "Recent benchmarks show continued scaling benefits in reasoning tasks.\n"
            "Newer models demonstrate emergent capabilities in multi-step planning,\n"
            "tool use, and code generation that were absent in smaller predecessors."
        )

    # Generic fallback
    return (
        "[SIMULATED WEB SEARCH — swap execute_web_search() for a real API in production]\n\n"
        f"Result 1 · bloomberg.com  (query: \"{query}\")\n"
        "Recent analysis shows significant activity in this area. Industry analysts\n"
        "note the landscape is evolving rapidly, with several key players announcing\n"
        "major strategic initiatives in Q4 2024 and early 2025.\n\n"
        f"Result 2 · reuters.com  (query: \"{query}\")\n"
        "Organisations are increasingly prioritising this domain, with budgets growing\n"
        "an average of 28% YoY. Key themes: consolidation, platform integration, and\n"
        "emerging regulatory frameworks.\n\n"
        f"Result 3 · hbr.org  (query: \"{query}\")\n"
        "72% of business leaders surveyed cited this as a top-5 strategic priority for\n"
        "2025, with the majority planning significant investment over the next 18 months."
    )


# ── calculator ────────────────────────────────────────────────────────────────

# Explicit allowlist of names available inside eval().
# Security: passing {"__builtins__": {}} as globals blocks all built-in access
# (import, open, exec, etc.).  Only the names in this dict survive.
_SAFE_MATH_SCOPE: dict[str, object] = {
    # Standard built-ins that are safe for math
    "abs": abs, "round": round, "min": min, "max": max, "sum": sum, "pow": pow,
    # math module — basic
    "sqrt": math.sqrt, "exp": math.exp,
    "floor": math.floor, "ceil": math.ceil,
    "factorial": math.factorial, "gcd": math.gcd,
    "hypot": math.hypot, "isfinite": math.isfinite,
    # math module — logarithms
    "log": math.log, "log2": math.log2, "log10": math.log10,
    # math module — trigonometry
    "sin": math.sin, "cos": math.cos, "tan": math.tan,
    "asin": math.asin, "acos": math.acos, "atan": math.atan, "atan2": math.atan2,
    # math module — constants
    "pi": math.pi, "e": math.e, "tau": math.tau, "inf": math.inf,
}

# String-level patterns to reject before calling eval — defence in depth.
_BLOCKED_PATTERNS = ("__", "import", "exec(", "eval(", "open(", "os.", "sys.",
                     "subprocess", "compile(", "globals(", "locals(", "vars(")


def execute_calculator(expression: str, description: str = "") -> str:
    """Safely evaluate a mathematical expression and return the result as a string.

    Security model:
        1. String-level blocklist rejects obviously dangerous patterns before eval.
        2. eval() is called with __builtins__ set to {} (empty dict), which strips
           all access to Python built-ins like __import__, open, exec, etc.
        3. Only the explicitly whitelisted math names in _SAFE_MATH_SCOPE are
           available as locals, so unknown names raise NameError rather than
           silently executing.

    This approach is appropriate for a trusted-input scenario (an LLM producing
    math expressions) but should NOT be used to evaluate arbitrary user-supplied
    strings in a public-facing context without additional sandboxing.
    """
    expression = expression.strip()
    if not expression:
        raise ValueError("expression cannot be empty")

    # Defence-in-depth: reject blocked patterns at the string level
    lower_expr = expression.lower()
    for pattern in _BLOCKED_PATTERNS:
        if pattern in lower_expr:
            raise ValueError(
                f"Expression contains a disallowed pattern ({pattern!r}): {expression!r}. "
                "Only mathematical expressions are permitted."
            )

    try:
        # globals={"__builtins__": {}} removes all built-in access
        raw = eval(expression, {"__builtins__": {}}, _SAFE_MATH_SCOPE)  # noqa: S307
    except ZeroDivisionError:
        raise ValueError(f"Division by zero in expression: {expression!r}")
    except NameError as exc:
        raise ValueError(
            f"Unsupported name in expression {expression!r}: {exc}. "
            f"Available functions: {sorted(k for k in _SAFE_MATH_SCOPE if callable(_SAFE_MATH_SCOPE[k]))}."
        )
    except SyntaxError as exc:
        raise ValueError(f"Invalid syntax in expression {expression!r}: {exc}")
    except Exception as exc:
        raise ValueError(f"Could not evaluate {expression!r}: {type(exc).__name__}: {exc}")

    # Format: drop unnecessary decimal places for whole-number floats
    if isinstance(raw, float):
        formatted = str(int(raw)) if raw.is_integer() else f"{raw:.6g}"
    elif isinstance(raw, complex):
        formatted = str(raw)
    else:
        formatted = str(raw)

    label = f"{description}: " if description else "Result: "
    return f"{label}{formatted}  (expression: {expression})"


# ── document_analyzer ─────────────────────────────────────────────────────────

_RISK_KEYWORDS: frozenset[str] = frozenset({
    "risk", "threat", "challenge", "concern", "danger", "vulnerability",
    "issue", "problem", "failure", "decline", "loss", "decrease", "drop",
    "warn", "warning", "caution", "uncertain", "uncertainty", "volatile",
    "competition", "regulation", "compliance", "legal", "lawsuit", "penalty",
    "breach", "exposure", "liability", "downside", "adverse",
})

_COMPARISON_KEYWORDS: frozenset[str] = frozenset({
    " vs ", "versus", "compared to", "compared with", "while ", "whereas",
    "unlike", "on the other hand", "in contrast", "however", "outperform",
    "underperform", "better than", "worse than", "ahead of", "behind",
})


# Per-analysis-type instruction fragments used by both the LLM and basic paths.
_ANALYSIS_PROMPTS: dict[str, str] = {
    "summarize": (
        "Provide a concise summary of this document in 3-5 bullet points. "
        "Each bullet must be a concrete, self-contained finding — not a vague restatement."
    ),
    "extract_facts": (
        "Extract all key facts, figures, and data points from this document. "
        "List each as a separate numbered item. Include the exact number or statistic "
        "and enough context to make the item meaningful on its own."
    ),
    "identify_risks": (
        "Identify all risks, challenges, threats, and concerns mentioned or implied in "
        "this document. For each risk, state: (1) what the risk is, (2) what it could "
        "affect, and (3) any magnitude or likelihood information given in the text."
    ),
    "compare": (
        "Identify the key comparisons, contrasts, or competing perspectives in this "
        "document. For each comparison, name the two things being compared and state "
        "the difference or trade-off the text describes."
    ),
}

# Haiku is fast and cheap — ideal for document analysis sub-calls.
_ANALYSIS_MODEL = "claude-haiku-4-5-20251001"


def execute_document_analyzer(
    text: str,
    analysis_type: str,
    focus_area: str = "",
    anthropic_client: anthropic.Anthropic | None = None,
) -> str:
    """Analyse a block of text, using an LLM when a client is available.

    Primary path (anthropic_client provided):
        Sends the text to claude-haiku with a focused instruction derived from
        analysis_type.  If focus_area is set, appends a targeting clause.
        The haiku call is capped at 1024 tokens — enough for structured analysis
        without burning tokens on a large model.

    Fallback path (no client, or LLM call fails):
        Falls back to the keyword/regex-based basic analyser so the tool always
        returns something useful even without an API connection.

    Args:
        text:             The document text to analyse.
        analysis_type:    One of: summarize | extract_facts | identify_risks | compare.
        focus_area:       Optional hint to narrow the analysis scope.
        anthropic_client: An initialised Anthropic client.  When None the basic
                          analyser is used directly.

    Returns:
        A formatted string with the analysis results.
    """
    if not text.strip():
        return "[document_analyzer] Received empty text — nothing to analyse."

    focus_note = f" · focus: {focus_area}" if focus_area else ""
    header = f"[Document Analysis (LLM) — {analysis_type}{focus_note}]\n\n"

    # ── LLM-powered path ──────────────────────────────────────────────────────
    if anthropic_client is not None:
        instruction = _ANALYSIS_PROMPTS.get(
            analysis_type,
            f"Analyse this document with focus on: {analysis_type}.",
        )
        if focus_area:
            instruction += f"  Focus specifically on aspects related to: {focus_area}."

        user_message = (
            f"{instruction}\n\n"
            f"<document>\n{text}\n</document>"
        )

        try:
            response = anthropic_client.messages.create(
                model=_ANALYSIS_MODEL,
                max_tokens=1024,
                messages=[{"role": "user", "content": user_message}],
            )
            llm_output = "\n".join(
                block.text for block in response.content if block.type == "text"
            ).strip()
            return header + llm_output

        except Exception as exc:  # noqa: BLE001
            # LLM call failed — surface the reason then fall through to basic.
            fallback_note = (
                f"[LLM analysis failed ({type(exc).__name__}: {exc}) — "
                "falling back to basic keyword analysis]\n\n"
            )
            return fallback_note + _basic_document_analyzer(text, analysis_type, focus_area)

    # ── Keyword/regex fallback ────────────────────────────────────────────────
    return _basic_document_analyzer(text, analysis_type, focus_area)


def _basic_document_analyzer(text: str, analysis_type: str, focus_area: str = "") -> str:
    """Keyword and regex-based text analysis — used when no LLM client is available."""
    word_count = len(text.split())
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    sentence_count = len(sentences)

    focus_note = f" · focus: {focus_area}" if focus_area else ""
    header = (
        f"[Document Analysis — {analysis_type}{focus_note}]\n"
        f"Stats: {word_count:,} words, {sentence_count} sentences\n\n"
    )

    if analysis_type == "summarize":
        preview = sentences[:3]
        if not preview:
            return header + "No extractable sentences found."
        summary = " ".join(preview)
        remaining = sentence_count - len(preview)
        note = f"\n\n[{remaining} more sentence(s) not shown]" if remaining > 0 else ""
        return header + "Summary (first 3 sentences):\n" + summary + note

    elif analysis_type == "extract_facts":
        fact_sentences = [s for s in sentences if re.search(r"\d", s)]
        if not fact_sentences:
            return header + "No sentences containing numbers were found."
        shown = fact_sentences[:10]
        lines = "\n".join(f"  {i+1}. {s}" for i, s in enumerate(shown))
        omitted = f"\n  … and {len(fact_sentences) - 10} more" if len(fact_sentences) > 10 else ""
        return header + f"Numeric facts ({len(fact_sentences)} found):\n{lines}{omitted}"

    elif analysis_type == "identify_risks":
        risk_sentences = [
            s for s in sentences
            if any(kw in s.lower() for kw in _RISK_KEYWORDS)
        ]
        if not risk_sentences:
            return header + "No explicit risk indicators detected in the text."
        shown = risk_sentences[:10]
        lines = "\n".join(f"  {i+1}. {s}" for i, s in enumerate(shown))
        omitted = f"\n  … and {len(risk_sentences) - 10} more" if len(risk_sentences) > 10 else ""
        return header + f"Risk indicators ({len(risk_sentences)} found):\n{lines}{omitted}"

    elif analysis_type == "compare":
        comparison_sentences = [
            s for s in sentences
            if any(kw in s.lower() for kw in _COMPARISON_KEYWORDS)
        ]
        if not comparison_sentences:
            return (
                header
                + "No explicit comparison language detected.\n"
                + "Tip: try analysis_type='summarize' or 'extract_facts' instead."
            )
        shown = comparison_sentences[:10]
        lines = "\n".join(f"  {i+1}. {s}" for i, s in enumerate(shown))
        omitted = (
            f"\n  … and {len(comparison_sentences) - 10} more"
            if len(comparison_sentences) > 10 else ""
        )
        return header + f"Comparison statements ({len(comparison_sentences)} found):\n{lines}{omitted}"

    else:
        valid = ["summarize", "extract_facts", "identify_risks", "compare"]
        return header + f"Unknown analysis_type {analysis_type!r}. Valid options: {valid}"


# ═══════════════════════════════════════════════════════════════════════════════
# PART 3 – TOOL REGISTRY
# ═══════════════════════════════════════════════════════════════════════════════

class ToolRegistry:
    """Centralised dispatcher for all agent tools.

    Responsibilities:
        - Holds the Anthropic-format tool schemas (returned via get_definitions()).
        - Maps tool names to callable wrappers that normalise API argument dicts
          into typed function calls.
        - Wraps every execution in timing, exception handling, and logging so
          callers never have to handle errors themselves — they always get a
          ToolResult back, success or failure.
    """

    def __init__(
        self,
        anthropic_client: anthropic.Anthropic | None = None,
    ) -> None:
        # Optional Anthropic client shared with the agent loop.  When provided,
        # it is forwarded to execute_document_analyzer so that tool can make its
        # own LLM sub-call for richer analysis.  When None, the keyword/regex
        # fallback is used automatically — no crash, no sentinel needed.
        self._anthropic_client: anthropic.Anthropic | None = anthropic_client

        # Maps ToolName → normaliser wrapper that accepts an arguments dict
        self._tools: dict[ToolName, Callable[[dict], str]] = {
            ToolName.web_search:        self._call_web_search,
            ToolName.calculator:        self._call_calculator,
            ToolName.document_analyzer: self._call_document_analyzer,
        }
        self._execution_log: list[ToolResult] = []

        # Per-tool counters for the lifetime of this registry instance.
        # _call_counts    – incremented once per agent-initiated tool call.
        # _retry_counts   – incremented when a first attempt fails and we retry.
        # _failure_counts – incremented only on final failure (after retry).
        self._call_counts: dict[ToolName, int] = {name: 0 for name in ToolName}
        self._retry_counts: dict[ToolName, int] = {name: 0 for name in ToolName}
        self._failure_counts: dict[ToolName, int] = {name: 0 for name in ToolName}

    # ── Public API ─────────────────────────────────────────────────────────────

    def get_definitions(self) -> list[dict]:
        """Return a copy of the Anthropic-format tool schemas for API requests.

        Returns a new list on every call so callers cannot accidentally mutate
        the module-level TOOL_DEFINITIONS constant.
        """
        return list(TOOL_DEFINITIONS)

    def execute(self, tool_name: str, arguments: dict) -> ToolResult:
        """Dispatch a tool call and always return a ToolResult.

        Wraps the call with:
            - ToolName validation (unknown names get a clean error result).
            - Wall-clock timing via time.perf_counter().
            - Broad exception catching so the agent loop never crashes on a
              tool error — it receives success=False with an actionable message.
            - Appending every result to the execution log for audit / replay.

        Args:
            tool_name:  The tool's string name (as returned by the Anthropic API).
            arguments:  The raw input dict from the tool_use content block.

        Returns:
            ToolResult with success=True and the output, or success=False and
            an error description if anything went wrong.
        """
        start = time.perf_counter()

        # Validate the tool name before doing anything else
        try:
            name = ToolName(tool_name)
        except ValueError:
            elapsed_ms = (time.perf_counter() - start) * 1_000
            # Use a sentinel tool_name since the supplied value is not valid
            result = ToolResult(
                tool_name=ToolName.web_search,  # arbitrary sentinel
                success=False,
                result="",
                error=(
                    f"UnknownTool: '{tool_name}' is not a registered tool. "
                    f"Valid names: {[t.value for t in ToolName]}"
                ),
                execution_time_ms=elapsed_ms,
            )
            self._execution_log.append(result)
            return result

        # Track this agent-initiated call (one increment per execute() call,
        # regardless of how many internal retry attempts are made).
        self._call_counts[name] += 1

        # Dispatch to the wrapper with one automatic retry on failure.
        # Attempt 0 = first try.  Attempt 1 = retry (after a 1-second pause).
        # The for/else pattern lets us detect cleanly when both attempts fail.
        last_exc: Exception | None = None
        result: ToolResult | None = None

        for attempt in range(2):
            try:
                output = self._tools[name](arguments)
                elapsed_ms = (time.perf_counter() - start) * 1_000
                result = ToolResult(
                    tool_name=name,
                    success=True,
                    result=output,
                    execution_time_ms=elapsed_ms,
                )
                break  # success — exit the retry loop
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if attempt == 0:
                    # First failure — record a retry and wait before the second attempt.
                    self._retry_counts[name] += 1
                    time.sleep(1)
                # attempt == 1: second failure — fall through to the else clause
        else:
            # Both attempts failed.  Build a failure ToolResult and record it.
            elapsed_ms = (time.perf_counter() - start) * 1_000
            self._failure_counts[name] += 1
            result = ToolResult(
                tool_name=name,
                success=False,
                result="",
                error=f"{type(last_exc).__name__}: {last_exc}",
                execution_time_ms=elapsed_ms,
            )

        self._execution_log.append(result)
        return result

    def get_execution_log(self) -> list[ToolResult]:
        """Return an immutable view of every ToolResult produced this session."""
        return list(self._execution_log)

    def get_stats(self) -> dict:
        """Return aggregate tool usage statistics for this session.

        Returns a dict with three top-level counters and a per-tool breakdown:

            total_calls    – total agent-initiated tool calls (each retry pair
                             counts as one call from the agent's perspective).
            total_failures – calls that still failed after the automatic retry.
            total_retries  – calls where the first attempt failed and a retry
                             was attempted (subset of total_calls).
            per_tool       – per-ToolName dict of {calls, retries, failures}.
        """
        return {
            "total_calls": sum(self._call_counts.values()),
            "total_failures": sum(self._failure_counts.values()),
            "total_retries": sum(self._retry_counts.values()),
            "per_tool": {
                name.value: {
                    "calls": self._call_counts[name],
                    "retries": self._retry_counts[name],
                    "failures": self._failure_counts[name],
                }
                for name in ToolName
            },
        }

    # ── Argument-normalisation wrappers ────────────────────────────────────────
    # Each wrapper extracts and validates the named parameters from the raw
    # arguments dict produced by the Anthropic API, then calls the matching
    # implementation function.  This isolates the API contract from the
    # function signatures so either side can evolve independently.

    def _call_web_search(self, arguments: dict) -> str:
        query: str = arguments.get("query", "").strip()
        if not query:
            raise ValueError("web_search requires a non-empty 'query' argument.")
        return execute_web_search(query)

    def _call_calculator(self, arguments: dict) -> str:
        expression: str = arguments.get("expression", "").strip()
        if not expression:
            raise ValueError("calculator requires a non-empty 'expression' argument.")
        description: str = arguments.get("description", "")
        return execute_calculator(expression, description)

    def _call_document_analyzer(self, arguments: dict) -> str:
        text: str = arguments.get("text", "").strip()
        if not text:
            raise ValueError("document_analyzer requires a non-empty 'text' argument.")
        analysis_type: str = arguments.get("analysis_type", "summarize")
        focus_area: str = arguments.get("focus_area", "")
        return execute_document_analyzer(
            text,
            analysis_type,
            focus_area,
            anthropic_client=self._anthropic_client,
        )


# ── Module-level singleton ─────────────────────────────────────────────────────
# Import this in core.py and anywhere else that needs to dispatch tool calls.
tool_registry = ToolRegistry()
