"""LangGraph agent node factories for the Indian Stock Market Sentiment Analyzer.

Each module exposes a ``make_*_node(...)`` factory that injects runtime
dependencies (settings, resilient LLM client, token tracker) and returns a
pure LangGraph node function accepting and returning ``AnalyzerState`` updates.
"""

from src.agents.corporate_updates_agent import make_corporate_updates_node
from src.agents.domain_agent import make_domain_node
from src.agents.news_agent import make_news_node
from src.agents.prediction_agent import make_prediction_node
from src.agents.top_stocks_agent import make_top_stocks_node
from src.agents.tracker_agent import make_tracker_node

__all__ = [
    "make_news_node",
    "make_domain_node",
    "make_top_stocks_node",
    "make_corporate_updates_node",
    "make_prediction_node",
    "make_tracker_node",
]
