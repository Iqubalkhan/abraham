"""Task 3 — Top 10 Shares per Domain Agent.

For every business domain selected by Task 2, resolves the top 10 Indian NSE
shares, enriches each ticker with recent price/performance/market-cap data via
``yfinance``, optionally attaches a concise LLM relevance note, and **always
appends** every row to ``latest_stock_list.csv``.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List

from src.config import Settings
from src.data_sources import (
    append_latest_stock_list_csv,
    fetch_stock_market_snapshot,
    get_domain_stock_candidates,
)
from src.llm_client import LLMCallError, ResilientLLMClient
from src.state import AnalyzerState, StockRow
from src.token_tracker import TokenTracker

logger = logging.getLogger(__name__)

AGENT_NAME = "top_stocks_agent"

_SYSTEM_PROMPT = """You are an Indian equity research analyst.
Given impacted NSE domains and their top 10 candidate stocks, write a crisp one-line
relevance note (max 15 words) explaining why each stock reacts to the domain news.

Return JSON with this exact schema:
{
  "notes": {
    "SYMBOL.NS": "Short 1-line relevance note"
  }
}"""


def make_top_stocks_node(
    settings: Settings,
    llm_client: ResilientLLMClient,
    tracker: TokenTracker,
) -> Callable[[AnalyzerState], Dict[str, Any]]:
    """Create the Task 3 LangGraph node function."""

    def top_stocks_node(state: AnalyzerState) -> Dict[str, Any]:
        tracker.register_agent(AGENT_NAME)
        run_id = state.get("run_id", "manual")
        timestamp_ist = state.get("timestamp_ist", "")
        impacted_domains = state.get("impacted_domains", [])
        dry_run = bool(state.get("dry_run", False))
        errors: List[str] = list(state.get("errors", []))

        top_stocks_by_domain: Dict[str, List[Dict[str, Any]]] = {}
        all_rows: List[Dict[str, Any]] = []

        for dom in impacted_domains:
            domain_name = str(dom.get("domain", "")).strip()
            if not domain_name:
                continue
            sentiment = str(dom.get("sentiment", "neutral"))
            impact_score = int(dom.get("impact_score", 5))
            rationale = str(dom.get("rationale", ""))

            candidates = get_domain_stock_candidates(domain_name, top_n=10)

            # One compact LLM call per domain to generate stock-specific relevance notes.
            notes_map: Dict[str, str] = {}
            if not dry_run:
                prompt_lines = [
                    f"Domain: {domain_name} | Sentiment: {sentiment} | Impact: {impact_score}/10",
                    f"Rationale: {rationale}",
                    "Stocks:",
                    *[f"- {sym}: {name}" for sym, name in candidates],
                ]
                try:
                    payload = llm_client.invoke_json(
                        AGENT_NAME, _SYSTEM_PROMPT, "\n".join(prompt_lines)
                    )
                    if isinstance(payload, dict) and isinstance(payload.get("notes"), dict):
                        notes_map = {str(k).upper(): str(v) for k, v in payload["notes"].items()}
                except (LLMCallError, ValueError) as exc:
                    err_msg = f"{AGENT_NAME} ({domain_name}): {exc}"
                    logger.error(err_msg)
                    errors.append(err_msg)

            domain_rows: List[Dict[str, Any]] = []
            for rank, (symbol, company_name) in enumerate(candidates, start=1):
                snap = fetch_stock_market_snapshot(symbol)
                note = notes_map.get(
                    symbol.upper(),
                    f"{sentiment.capitalize()} sector exposure ({domain_name})"
                    if dry_run
                    else f"Top {domain_name} constituent",
                )
                row = StockRow(
                    run_id=run_id,
                    timestamp_ist=timestamp_ist,
                    domain=domain_name,
                    sentiment=sentiment,
                    impact_score=impact_score,
                    rank=rank,
                    symbol=symbol,
                    company_name=company_name,
                    last_price=snap["last_price"],
                    change_1d_pct=snap["change_1d_pct"],
                    change_5d_pct=snap["change_5d_pct"],
                    market_cap_cr=snap["market_cap_cr"],
                    relevance_note=note,
                ).model_dump()
                domain_rows.append(row)
                all_rows.append(row)

            top_stocks_by_domain[domain_name] = domain_rows

        # Always append new rows to latest_stock_list.csv (requirement FR-3).
        appended_count = append_latest_stock_list_csv(settings.latest_stock_csv, all_rows)
        logger.info(
            "[Task 3 - %s] Appended %d stock rows across %d domains to %s",
            AGENT_NAME,
            appended_count,
            len(top_stocks_by_domain),
            settings.latest_stock_csv,
        )

        return {
            "top_stocks_by_domain": top_stocks_by_domain,
            "appended_stock_rows": all_rows,
            "errors": errors,
        }

    return top_stocks_node
