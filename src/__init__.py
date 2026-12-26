"""Indian Stock Market Sentiment Analyzer core package.

This package houses configuration, shared LangGraph state definitions,
the resilient LLM wrapper (3-retry policy + 5-minute timeout + fallback),
token tracking telemetry, external market/news data sources, and all
specialized LangGraph agents.
"""

__all__ = [
    "config",
    "state",
    "token_tracker",
    "llm_client",
    "data_sources",
    "graph",
]

__version__ = "1.0.0"
