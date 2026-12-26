"""LangGraph workflow builder for the Indian Stock Market Sentiment Analyzer.

Pipeline execution order:
    START -> news_agent (Task 1)
          -> domain_agent (Task 2)
          -> top_stocks_agent (Task 3 -> appends latest_stock_list.csv)
          -> corporate_updates_agent (Task 5 -> dividends, meetings, results)
          -> prediction_agent (Task 4 -> mystocklist.csv UP/FALL forecast)
          -> token_tracker_agent (agent-wise & total token usage report)
          -> END

Note: Task 5 runs intentionally right before Task 4 so the Prediction Agent
can factor real dividend notices, shareholder/board meetings, and upcoming or
reported quarterly results into every UP/FALL prediction.
"""

from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph

from src.agents import (
    make_corporate_updates_node,
    make_domain_node,
    make_news_node,
    make_prediction_node,
    make_top_stocks_node,
    make_tracker_node,
)
from src.config import Settings
from src.llm_client import ResilientLLMClient
from src.state import AnalyzerState
from src.token_tracker import TokenTracker


def build_analyzer_graph(
    settings: Settings,
    llm_client: ResilientLLMClient,
    tracker: TokenTracker,
) -> Any:
    """Compile and return the stateful LangGraph workflow."""
    graph = StateGraph(AnalyzerState)

    # Register every agent node.
    graph.add_node("news_agent", make_news_node(settings, llm_client, tracker))
    graph.add_node("domain_agent", make_domain_node(settings, llm_client, tracker))
    graph.add_node("top_stocks_agent", make_top_stocks_node(settings, llm_client, tracker))
    graph.add_node(
        "corporate_updates_agent",
        make_corporate_updates_node(settings, llm_client, tracker),
    )
    graph.add_node("prediction_agent", make_prediction_node(settings, llm_client, tracker))
    graph.add_node("token_tracker_agent", make_tracker_node(settings, tracker))

    # Wire deterministic execution edges.
    graph.add_edge(START, "news_agent")
    graph.add_edge("news_agent", "domain_agent")
    graph.add_edge("domain_agent", "top_stocks_agent")
    graph.add_edge("top_stocks_agent", "corporate_updates_agent")
    graph.add_edge("corporate_updates_agent", "prediction_agent")
    graph.add_edge("prediction_agent", "token_tracker_agent")
    graph.add_edge("token_tracker_agent", END)

    return graph.compile()
