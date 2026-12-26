"""Task 5 — Corporate Updates & Earnings Events Agent.

Monitors the latest corporate actions for watchlist stocks (``mystocklist.csv``)
and optionally top domain stocks, specifically looking for:
- Dividend notices / payouts
- Shareholder meetings (AGM, EGM) / board meetings planned
- Upcoming quarterly results dates
- Whether recent quarterly results got **better**, **worse**, or **inline**
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List

from src.config import Settings
from src.data_sources import fetch_stock_corporate_raw_data, load_watchlist_csv
from src.llm_client import LLMCallError, ResilientLLMClient
from src.state import AnalyzerState, CorporateUpdate
from src.token_tracker import TokenTracker

logger = logging.getLogger(__name__)

AGENT_NAME = "corporate_updates_agent"

_SYSTEM_PROMPT = """You are an Indian corporate-filings and earnings analyst.
Given raw Yahoo Finance data and Google News headlines for a list of NSE stocks,
extract concrete corporate updates for EACH stock:
1. Dividend notices or declared payouts
2. Planned shareholder meetings (AGM/EGM) or board meetings
3. Upcoming quarterly results date (if known)
4. Quarterly results quality: "better", "worse", "inline", "upcoming", or "unknown"
5. Other material updates (splits, bonus, buybacks, major orders, regulatory notices)

Return JSON with this exact schema:
{
  "updates": [
    {
      "symbol": "SYMBOL.NS",
      "company_name": "Company Name",
      "dividend_notice": "Summary or 'None detected'",
      "shareholder_meeting_notice": "Summary or 'None detected'",
      "upcoming_results_date": "Date string or 'Unknown'",
      "quarterly_results_quality": "better | worse | inline | upcoming | unknown",
      "results_summary": "1-2 sentence summary of earnings trend or upcoming expectation.",
      "other_material_updates": ["Optional short bullet"]
    }
  ]
}"""


def _collect_target_stocks(state: AnalyzerState, settings: Settings) -> List[Dict[str, str]]:
    """Build deduplicated target stock list from ``mystocklist.csv`` (and optionally Task 3)."""
    watchlist = state.get("watchlist_stocks") or load_watchlist_csv(settings.watchlist_csv)
    seen: set[str] = set()
    targets: List[Dict[str, str]] = []

    for row in watchlist:
        sym = str(row.get("symbol", "")).upper()
        if sym and sym not in seen:
            seen.add(sym)
            targets.append({"symbol": sym, "company_name": str(row.get("company_name", ""))})

    # Optional flag to also scan top 2 stocks from each impacted domain.
    if state.get("include_domain_updates", False):
        for rows in state.get("top_stocks_by_domain", {}).values():
            for row in rows[:2]:
                sym = str(row.get("symbol", "")).upper()
                if sym and sym not in seen:
                    seen.add(sym)
                    targets.append({"symbol": sym, "company_name": str(row.get("company_name", ""))})

    return targets


def _dry_run_update(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Deterministic keyword classifier used in ``--dry-run`` mode or LLM fallback."""
    headlines: List[str] = raw.get("recent_news", [])
    joined = " | ".join(headlines).lower()

    div_notice = (
        f"Recent dividends: {', '.join(raw['recent_dividends'])}"
        if raw.get("recent_dividends")
        else ("Mentioned in recent news" if "dividend" in joined else "None detected")
    )
    meeting_notice = (
        "AGM / board / shareholder meeting headline detected"
        if any(k in joined for k in ["agm", "egm", "shareholder", "board meeting"])
        else "None detected"
    )
    quality = "unknown"
    if any(k in joined for k in ["profit jumps", "beats", "surge", "rises", "strong q", "better"]):
        quality = "better"
    elif any(k in joined for k in ["profit falls", "misses", "slump", "declines", "loss", "worse"]):
        quality = "worse"
    elif raw.get("upcoming_earnings_date") not in ("", "Unknown"):
        quality = "upcoming"

    return CorporateUpdate(
        symbol=raw["symbol"],
        company_name=raw.get("company_name", ""),
        dividend_notice=div_notice,
        shareholder_meeting_notice=meeting_notice,
        upcoming_results_date=str(raw.get("upcoming_earnings_date", "Unknown")),
        quarterly_results_quality=quality,
        results_summary="Classified from headlines/calendar data without LLM.",
        other_material_updates=[],
        source_headlines=headlines[:4],
    ).model_dump()


def make_corporate_updates_node(
    settings: Settings,
    llm_client: ResilientLLMClient,
    tracker: TokenTracker,
) -> Callable[[AnalyzerState], Dict[str, Any]]:
    """Create the Task 5 LangGraph node function."""

    def corporate_updates_node(state: AnalyzerState) -> Dict[str, Any]:
        tracker.register_agent(AGENT_NAME)
        dry_run = bool(state.get("dry_run", False))
        errors: List[str] = list(state.get("errors", []))

        watchlist_stocks = state.get("watchlist_stocks") or load_watchlist_csv(settings.watchlist_csv)
        targets = _collect_target_stocks({**state, "watchlist_stocks": watchlist_stocks}, settings)
        logger.info("[Task 5 - %s] Fetching corporate updates for %d stocks.", AGENT_NAME, len(targets))

        raw_bundles: List[Dict[str, Any]] = []
        for item in targets:
            raw_bundles.append(
                fetch_stock_corporate_raw_data(item["symbol"], item.get("company_name", ""))
            )

        if dry_run or not raw_bundles:
            updates = [_dry_run_update(raw) for raw in raw_bundles]
            return {
                "watchlist_stocks": watchlist_stocks,
                "corporate_updates": updates,
                "errors": errors,
            }

        # Batch stocks into chunks of 5 to keep prompts compact and well under token limits.
        updates_by_symbol: Dict[str, Dict[str, Any]] = {}
        chunk_size = 5
        for start in range(0, len(raw_bundles), chunk_size):
            chunk = raw_bundles[start : start + chunk_size]
            prompt_blocks: List[str] = []
            for raw in chunk:
                divs = ", ".join(raw["recent_dividends"]) or "None"
                headlines = "\n".join(f"  - {h}" for h in raw["recent_news"][:6]) or "  - None"
                prompt_blocks.append(
                    f"Stock: {raw['symbol']} ({raw.get('company_name', '')})\n"
                    f"Upcoming Earnings Date: {raw['upcoming_earnings_date']}\n"
                    f"Recent Dividends: {divs}\n"
                    f"Headlines:\n{headlines}"
                )
            prompt = "\n\n".join(prompt_blocks)

            try:
                payload = llm_client.invoke_json(AGENT_NAME, _SYSTEM_PROMPT, prompt)
                parsed_list = payload.get("updates", []) if isinstance(payload, dict) else []
                for entry in parsed_list:
                    try:
                        sym = str(entry.get("symbol", "")).upper()
                        matching_raw = next((r for r in chunk if r["symbol"].upper() == sym), None)
                        if matching_raw:
                            entry.setdefault("source_headlines", matching_raw["recent_news"][:4])
                            entry.setdefault("company_name", matching_raw.get("company_name", ""))
                        validated = CorporateUpdate.model_validate(entry).model_dump()
                        updates_by_symbol[validated["symbol"].upper()] = validated
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("[%s] Skipping malformed update %s: %s", AGENT_NAME, entry, exc)
            except (LLMCallError, ValueError) as exc:
                err_msg = f"{AGENT_NAME} (batch {start + 1}-{start + len(chunk)}): {exc}"
                logger.error(err_msg)
                errors.append(err_msg)

        # Ensure every requested stock has an entry (fallback to deterministic parse if missing).
        final_updates: List[Dict[str, Any]] = []
        for raw in raw_bundles:
            sym = raw["symbol"].upper()
            final_updates.append(updates_by_symbol.get(sym, _dry_run_update(raw)))

        logger.info("[Task 5 - %s] Prepared corporate updates for %d stocks.", AGENT_NAME, len(final_updates))
        return {
            "watchlist_stocks": watchlist_stocks,
            "corporate_updates": final_updates,
            "errors": errors,
        }

    return corporate_updates_node
