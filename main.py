"""
main.py – CLI entry point for the AI Research Agent.

This module will be the single runnable entry point.  It is responsible for:

1. Bootstrapping
       - Load and validate Config (config.py).
       - Print any configuration warnings via rich so they are visible but
         non-fatal.
       - Initialise the ToolRegistry with all available tools (agent/tools.py).

2. CLI interface (using argparse or rich's Prompt)
       - Accept a business question from the user either as a positional
         command-line argument or interactively via a styled rich prompt.
       - Optionally accept --context / -c for background context.
       - Optionally accept --max-steps / -n to override MAX_AGENT_STEPS for
         this single run.
       - Optionally accept --output / -o {json,pretty} to control how the
         ResearchResult is printed.

3. Running the agent
       - Construct a ResearchRequest from the CLI inputs (agent/models.py).
       - Instantiate ResearchAgent (agent/core.py) with the loaded config.
       - Call agent.run(request) and await the ResearchResult.

4. Displaying results
       - In "pretty" mode: render the ResearchResult as a rich Panel with
         colour-coded sections (Answer, Sources, Confidence, Steps taken).
       - In "json" mode: print model_dump_json(indent=2) so results can be
         piped to other tools.

5. Exit codes
       - 0 on success.
       - 1 on configuration errors (missing API key, etc.).
       - 2 on agent runtime errors.

Example future usage:
    python main.py "What are the top 3 AI chip suppliers in 2025?"
    python main.py -c "We are evaluating GPU vendors" "Compare NVIDIA vs AMD"
    python main.py --output json "Summarise recent LLM benchmarks" | jq .answer
"""

# TODO: implement CLI bootstrap and agent invocation


def main() -> None:
    """Placeholder – CLI entry point coming in a future step."""
    pass


if __name__ == "__main__":
    main()
