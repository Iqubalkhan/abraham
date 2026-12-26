"""Task 4 — Portfolio UP / FALL Prediction Agent.

Reads ``mystocklist.csv`` holdings and synthesizes:
- Global & India news summary (Task 1)
- Impacted business domain sentiment (Task 2)
- Recent price momentum snapshots (Task 3 / market data)
- Corporate updates: dividends, meetings, upcoming/reported results (Task 5)

Outputs a directional **UP** or **FALL** prediction per stock with confidence,
horizon, catalysts, risks, and rationale.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List

from src.config import Settings
from src.data_sources import fetch_stock_market_snapshot, load_watchlist_csv
from src.llm_client import LLMCallError, ResilientLLMClient
from src.state import AnalyzerState, StockPrediction
from src.token_tracker import TokenTracker

logger = logging.getLogger(__name__)

AGENT_NAME = "prediction_agent"

_SYSTEM_PROMPT = """You are a disciplined Indian stock market research analyst.
For each stock in the user's watchlist (mystocklist.csv), predict whether the stock
is more likely to go **UP** or **FALL** over the next 1-5 trading days based strictly
on the provided global/India news, impacted domain sentiment, corporate updates
(dividends, AGM/meetings, upcoming/reported quarterly results), and recent price trend.

Note: These are informational sentiment-based analytical estimates, not guaranteed advice.

Return JSON with this exact schema:
{
  "predictions": [
    {
      "symbol": "SYMBOL.NS",
      "company_name": "Company Name",
      "sector": "Sector",
      "prediction": "UP | FALL",
      "confidence_pct": 0-100 integer,
      "horizon": "1-5 trading days",
      "key_catalysts": ["Catalyst 1"],
      "key_risks": ["Risk 1"],
      "rationale": "2-3 concise sentences explaining the UP/FALL call."
    }
  ]
}"""


def _domain_sentiment_score(sector: str, impacted_domains: List[Dict[str, Any]]) -> tuple[str, int]:
    """Find matching domain sentiment and impact score for a watchlist stock's sector."""
    sector_low = sector.lower()
    for dom in impacted_domains:
        dom_low = str(dom.get("domain", "")).lower()
        if sector_low and (sector_low in dom_low or dom_low in sector_low):
            return str(dom.get("sentiment", "neutral")), int(dom.get("impact_score", 5))
    return "neutral", 5


def _dry_run_prediction(
    stock: Dict[str, Any],
    impacted_domains: List[Dict[str, Any]],
    update: Dict[str, Any],
    snapshot: Dict[str, Any],
) -> Dict[str, Any]:
    """Rule-based directional estimate used only in ``--dry-run`` mode or LLM fallback."""
    score = 0
    catalysts: List[str] = []
    risks: List[str] = []

    sentiment, impact = _domain_sentiment_score(stock.get("sector", ""), impacted_domains)
    if sentiment == "bullish":
        score += 2
        catalysts.append(f"Bullish sector trend ({impact}/10)")
    elif sentiment == "bearish":
        score -= 2
        risks.append(f"Bearish sector trend ({impact}/10)")

    quality = str(update.get("quarterly_results_quality", "unknown"))
    if quality == "better":
        score += 2
        catalysts.append("Positive quarterly results signal")
    elif quality == "worse":
        score -= 2
        risks.append("Weak quarterly results signal")

    chg_5d = snapshot.get("change_5d_pct")
    if isinstance(chg_5d, (int, float)):
        if chg_5d > 0.5:
            score += 1
            catalysts.append(f"Positive 5D momentum ({chg_5d:+.2f}%)")
        elif chg_5d < -0.5:
            score -= 1
            risks.append(f"Negative 5D momentum ({chg_5d:+.2f}%)")

    direction = "UP" if score >= 0 else "FALL"
    confidence = min(80, 50 + abs(score) * 8)

    return StockPrediction(
        symbol=stock["symbol"],
        company_name=stock.get("company_name", ""),
        sector=stock.get("sector", ""),
        prediction=direction,
        confidence_pct=confidence,
        horizon="1-5 trading days",
        key_catalysts=catalysts or ["No strong bullish catalyst detected"],
        key_risks=risks or ["General market volatility"],
        rationale="[DRY RUN / FALLBACK] Heuristic call from sector sentiment, results signal, and 5D momentum.",
    ).model_dump()


def make_prediction_node(
    settings: Settings,
    llm_client: ResilientLLMClient,
    tracker: TokenTracker,
) -> Callable[[AnalyzerState], Dict[str, Any]]:
    """Create the Task 4 LangGraph node function."""

    def prediction_node(state: AnalyzerState) -> Dict[str, Any]:
        tracker.register_agent(AGENT_NAME)
        dry_run = bool(state.get("dry_run", False))
        errors: List[str] = list(state.get("errors", []))

        watchlist = state.get("watchlist_stocks") or load_watchlist_csv(settings.watchlist_csv)
        impacted_domains = state.get("impacted_domains", [])
        updates_map = {
            str(u.get("symbol", "")).upper(): u for u in state.get("corporate_updates", [])
        }

        # Enrich each watchlist stock with recent price snapshots for momentum context.
        snapshots: Dict[str, Dict[str, Any]] = {}
        for stock in watchlist:
            sym = stock["symbol"].upper()
            snapshots[sym] = fetch_stock_market_snapshot(sym)

        logger.info("[Task 4 - %s] Generating UP/FALL predictions for %d watchlist stocks.", AGENT_NAME, len(watchlist))

        if dry_run:
            predictions = [
                _dry_run_prediction(
                    stock,
                    impacted_domains,
                    updates_map.get(stock["symbol"].upper(), {}),
                    snapshots.get(stock["symbol"].upper(), {}),
                )
                for stock in watchlist
            ]
            return {"predictions": predictions, "errors": errors}

        domain_lines = [
            f"- {d['domain']}: {d['sentiment']} (impact {d['impact_score']}/10) — {d.get('rationale', '')}"
            for d in impacted_domains
        ]
        stock_lines: List[str] = []
        for stock in watchlist:
            sym = stock["symbol"].upper()
            snap = snapshots.get(sym, {})
            upd = updates_map.get(sym, {})
            stock_lines.append(
                f"Stock: {sym} | Name: {stock.get('company_name', '')} | Sector: {stock.get('sector', '')}\n"
                f"  Price: {snap.get('last_price')} | 1D%: {snap.get('change_1d_pct')} | 5D%: {snap.get('change_5d_pct')}\n"
                f"  Dividend: {upd.get('dividend_notice', 'Unknown')} | Meeting: {upd.get('shareholder_meeting_notice', 'Unknown')}\n"
                f"  Upcoming Results: {upd.get('upcoming_results_date', 'Unknown')} | Results Quality: {upd.get('quarterly_results_quality', 'unknown')}\n"
                f"  Corporate Summary: {upd.get('results_summary', 'N/A')}"
            )

        prompt = (
            f"Global News Summary:\n{state.get('news_summary', '')}\n\n"
            f"India Focus Summary:\n{state.get('india_focus_summary', '')}\n\n"
            f"Impacted Domains:\n" + "\n".join(domain_lines) + "\n\n"
            f"Watchlist Stocks (mystocklist.csv):\n" + "\n\n".join(stock_lines)
        )

        parsed_by_symbol: Dict[str, Dict[str, Any]] = {}
        try:
            payload = llm_client.invoke_json(AGENT_NAME, _SYSTEM_PROMPT, prompt)
            raw_preds = payload.get("predictions", []) if isinstance(payload, dict) else []
            for item in raw_preds:
                try:
                    # Normalize direction to exact uppercase UP / FALL literal.
                    direction = str(item.get("prediction", "UP")).strip().upper()
                    item["prediction"] = "FALL" if direction in {"FALL", "DOWN", "BEARISH", "SELL"} else "UP"
                    validated = StockPrediction.model_validate(item).model_dump()
                    parsed_by_symbol[validated["symbol"].upper()] = validated
                except Exception as exc:  # noqa: BLE001
                    logger.warning("[%s] Skipping malformed prediction %s: %s", AGENT_NAME, item, exc)
        except (LLMCallError, ValueError) as exc:
            err_msg = f"{AGENT_NAME}: {exc}"
            logger.error(err_msg)
            errors.append(err_msg)

        final_predictions: List[Dict[str, Any]] = []
        for stock in watchlist:
            sym = stock["symbol"].upper()
            final_predictions.append(
                parsed_by_symbol.get(
                    sym,
                    _dry_run_prediction(
                        stock,
                        impacted_domains,
                        updates_map.get(sym, {}),
                        snapshots.get(sym, {}),
                    ),
                )
            )

        return {"predictions": final_predictions, "errors": errors}

    return prediction_node
