"""Task 1 — Global & Indian News Agent.

Fetches the latest headlines from USA, Europe, Africa, Gulf, Asia, and
specifically India via regional RSS feeds (plus optional NewsAPI), then
synthesizes a compact macro summary and India-focused briefing using the LLM.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List

from src.config import REQUIRED_REGIONS, Settings
from src.data_sources import fetch_regional_news
from src.llm_client import LLMCallError, ResilientLLMClient
from src.state import AnalyzerState
from src.token_tracker import TokenTracker

logger = logging.getLogger(__name__)

AGENT_NAME = "news_agent"

_SYSTEM_PROMPT = """You are a senior global macro & Indian equity market news analyst.
Analyze the latest news headlines grouped by region: USA, Europe, Africa, Gulf, Asia, and India.
Pay extra attention to how global events (Fed/ECB rates, crude oil/OPEC, geopolitics, tariffs,
FX/USD-INR, China/Asia demand, FII/DII flows, RBI policy, earnings) specifically affect the Indian stock market (NSE/BSE).

Return JSON with this exact schema:
{
  "global_summary": "Concise 4-6 sentence synthesis covering USA, Europe, Africa, Gulf, and Asia.",
  "india_focus_summary": "Concise 4-6 sentence synthesis highlighting India-specific news and global spillover into Nifty/Sensex."
}"""


def _format_headlines_for_prompt(regional_news: Dict[str, List[Dict[str, Any]]]) -> str:
    """Format fetched headlines into a compact, token-efficient prompt block."""
    blocks: List[str] = []
    for region in REQUIRED_REGIONS:
        articles = regional_news.get(region, [])
        if not articles:
            blocks.append(f"## {region}\n- (No headlines retrieved)")
            continue
        lines = [f"## {region} ({len(articles)} items)"]
        for idx, art in enumerate(articles, start=1):
            src = f" [{art['source']}]" if art.get("source") else ""
            summary = f" — {art['summary']}" if art.get("summary") else ""
            lines.append(f"{idx}. {art['title']}{src}{summary}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def make_news_node(
    settings: Settings,
    llm_client: ResilientLLMClient,
    tracker: TokenTracker,
) -> Callable[[AnalyzerState], Dict[str, Any]]:
    """Create the Task 1 LangGraph node function."""

    def news_node(state: AnalyzerState) -> Dict[str, Any]:
        tracker.register_agent(AGENT_NAME)
        max_per_region = int(state.get("max_news_per_region", 8))
        dry_run = bool(state.get("dry_run", False))
        errors: List[str] = list(state.get("errors", []))

        logger.info("[Task 1 - %s] Fetching news across %s", AGENT_NAME, ", ".join(REQUIRED_REGIONS))
        regional_news = fetch_regional_news(
            max_per_region=max_per_region,
            newsapi_key=settings.newsapi_key,
        )
        total_items = sum(len(v) for v in regional_news.values())
        logger.info("[Task 1 - %s] Retrieved %d deduplicated headlines.", AGENT_NAME, total_items)

        if dry_run:
            return {
                "regional_news": regional_news,
                "news_summary": f"[DRY RUN] Collected {total_items} headlines across {len(REQUIRED_REGIONS)} regions.",
                "india_focus_summary": f"[DRY RUN] Collected {len(regional_news.get('India', []))} India-specific headlines.",
                "errors": errors,
            }

        prompt = _format_headlines_for_prompt(regional_news)
        try:
            payload = llm_client.invoke_json(AGENT_NAME, _SYSTEM_PROMPT, prompt)
            global_summary = str(payload.get("global_summary", "")).strip()
            india_summary = str(payload.get("india_focus_summary", "")).strip()
        except (LLMCallError, ValueError) as exc:
            err_msg = f"{AGENT_NAME}: {exc}"
            logger.error(err_msg)
            errors.append(err_msg)
            global_summary = f"LLM summary unavailable; {total_items} raw headlines passed downstream."
            india_summary = f"{len(regional_news.get('India', []))} India headlines passed downstream."

        return {
            "regional_news": regional_news,
            "news_summary": global_summary,
            "india_focus_summary": india_summary,
            "errors": errors,
        }

    return news_node
