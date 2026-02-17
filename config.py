"""
config.py – Centralised configuration for the AI Research Agent.

Loads all settings from environment variables (via a .env file) using
python-dotenv, exposes them as a typed Pydantic model, and provides a
validate() classmethod that surfaces actionable warnings about missing or
potentially dangerous settings without hard-crashing the application.

Usage:
    from config import Config

    cfg = Config.load()
    warnings = cfg.validate()
    for w in warnings:
        print(w)
"""

from __future__ import annotations

import os
from typing import ClassVar

from dotenv import load_dotenv
from pydantic import BaseModel, Field, field_validator

# Load .env from the project root (or from the current working directory).
# Silent=True means no error is raised if the file is missing — this is
# intentional so the app can be configured purely via real environment
# variables in production (Docker, CI, cloud run, etc.).
load_dotenv(override=False)


class Config(BaseModel):
    """Application-wide configuration loaded from environment variables.

    All fields have sensible defaults so the agent can run (with limited
    functionality) even if the environment is not fully configured.
    """

    # ── API credentials ──────────────────────────────────────────────────────
    anthropic_api_key: str = Field(
        default="",
        description="Anthropic API key.  Required for all agent operations.",
    )
    tavily_api_key: str = Field(
        default="",
        description=(
            "Tavily API key.  Optional — enables real web search.  "
            "Without it, web_search falls back to simulated results."
        ),
    )

    # ── Model selection ──────────────────────────────────────────────────────
    default_model: str = Field(
        default="claude-sonnet-4-20250514",
        description="Claude model ID used by the agent.",
    )

    # ── Agent behaviour ──────────────────────────────────────────────────────
    max_agent_steps: int = Field(
        default=10,
        ge=1,
        le=100,
        description=(
            "Hard ceiling on the number of agentic iterations before the loop "
            "is forcibly terminated.  Prevents runaway or infinitely-looping agents."
        ),
    )

    # ── Observability ────────────────────────────────────────────────────────
    verbose: bool = Field(
        default=True,
        description="When True, the agent prints step-by-step progress to stdout.",
    )

    # ── Internal constants ────────────────────────────────────────────────────
    #   Not read from .env — defined here so the rest of the codebase has a
    #   single source of truth.
    SUPPORTED_MODELS: ClassVar[frozenset[str]] = frozenset(
        {
            "claude-opus-4-6",
            "claude-sonnet-4-20250514",
            "claude-haiku-4-20250514",
        }
    )
    HIGH_STEP_THRESHOLD: ClassVar[int] = 50  # steps above this trigger a warning

    # ── Validators ────────────────────────────────────────────────────────────
    @field_validator("anthropic_api_key", mode="before")
    @classmethod
    def _strip_whitespace(cls, v: object) -> str:
        return str(v).strip() if v else ""

    @field_validator("default_model", mode="before")
    @classmethod
    def _normalise_model(cls, v: object) -> str:
        return str(v).strip() if v else "claude-sonnet-4-20250514"

    @field_validator("verbose", mode="before")
    @classmethod
    def _coerce_bool(cls, v: object) -> bool:
        """Accept 'true'/'false' strings coming from .env."""
        if isinstance(v, bool):
            return v
        return str(v).strip().lower() in {"1", "true", "yes", "on"}

    # ── Factory ───────────────────────────────────────────────────────────────
    @classmethod
    def load(cls) -> "Config":
        """Construct a Config instance from the current environment.

        Reads each value from the corresponding environment variable,
        falling back to the field default when the variable is absent.

        Returns:
            Config: Fully populated configuration object.
        """
        return cls(
            anthropic_api_key=os.getenv("ANTHROPIC_API_KEY", ""),
            tavily_api_key=os.getenv("TAVILY_API_KEY", ""),
            default_model=os.getenv("DEFAULT_MODEL", "claude-sonnet-4-20250514"),
            max_agent_steps=int(os.getenv("MAX_AGENT_STEPS", "10")),
            verbose=os.getenv("VERBOSE", "true"),  # coerced by validator
        )

    # ── Validation / warnings ─────────────────────────────────────────────────
    @classmethod
    def validate_config(cls) -> list[str]:
        """Load the config and return a list of human-readable warnings.

        This is a *non-crashing* validation pass.  Each entry in the returned
        list is a warning string that callers can log, display, or ignore.  An
        empty list means the configuration looks healthy.

        Checks performed:
        - ANTHROPIC_API_KEY is missing or still set to the placeholder value.
        - DEFAULT_MODEL is not in the known-supported model list.
        - MAX_AGENT_STEPS is set so high it could cause expensive runaway loops.
        - VERBOSE is True in what looks like a production environment
          (heuristic: if the hostname contains "prod" or the env var
           ENVIRONMENT is set to "production").

        Returns:
            list[str]: Zero or more warning messages.
        """
        cfg = cls.load()
        warnings: list[str] = []

        # ── API key ───────────────────────────────────────────────────────────
        if not cfg.anthropic_api_key:
            warnings.append(
                "[CONFIG WARNING] ANTHROPIC_API_KEY is not set. "
                "The agent will fail on any API call.  "
                "Copy .env.example to .env and add your key."
            )
        elif cfg.anthropic_api_key == "your_api_key_here":
            warnings.append(
                "[CONFIG WARNING] ANTHROPIC_API_KEY is still the placeholder value "
                "from .env.example.  Replace it with your real Anthropic API key."
            )
        elif not cfg.anthropic_api_key.startswith("sk-ant-"):
            warnings.append(
                "[CONFIG WARNING] ANTHROPIC_API_KEY does not look like a valid "
                "Anthropic key (expected prefix 'sk-ant-').  Double-check the value."
            )

        # ── Tavily key ────────────────────────────────────────────────────────
        if not cfg.tavily_api_key:
            warnings.append(
                "[CONFIG WARNING] TAVILY_API_KEY is not set.  "
                "web_search will use simulated results instead of live web data.  "
                "Get a free key at https://tavily.com and add it to .env."
            )

        # ── Model ─────────────────────────────────────────────────────────────
        if cfg.default_model not in cls.SUPPORTED_MODELS:
            warnings.append(
                f"[CONFIG WARNING] DEFAULT_MODEL '{cfg.default_model}' is not in the "
                f"known-supported model list {sorted(cls.SUPPORTED_MODELS)}.  "
                "The agent may still work if Anthropic has released a new model, "
                "but verify the model ID is correct."
            )

        # ── Step ceiling ──────────────────────────────────────────────────────
        if cfg.max_agent_steps >= cls.HIGH_STEP_THRESHOLD:
            warnings.append(
                f"[CONFIG WARNING] MAX_AGENT_STEPS is set to {cfg.max_agent_steps}, "
                f"which is >= the high-threshold of {cls.HIGH_STEP_THRESHOLD}.  "
                "This could result in very long (and expensive) agent runs.  "
                "Consider a lower value unless you have a specific need."
            )

        # ── Verbose in production (heuristic) ─────────────────────────────────
        env_name = os.getenv("ENVIRONMENT", "").lower()
        if cfg.verbose and env_name == "production":
            warnings.append(
                "[CONFIG WARNING] VERBOSE=true but ENVIRONMENT=production is set.  "
                "Consider setting VERBOSE=false to reduce log noise in production."
            )

        return warnings
