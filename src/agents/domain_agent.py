"""Task 2 — Sector / Business Domain Impact Agent.

Analyzes global and Indian news collected by Task 1 and identifies which
Indian business domains/categories will be impacted, along with sentiment
direction, impact severity (1-10), affected regions, and supporting drivers.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List

from src.config import REQUIRED_REGIONS, SUPPORTED_DOMAINS, Settings
from src.llm_client import LLMCallError, ResilientLLMClient
from src.state import AnalyzerState, DomainImpact
from src.token_tracker import TokenTracker

logger = logging.getLogger(__name__)

AGENT_NAME = "domain_agent"

_SYSTEM_PROMPT = f"""You are an Indian equity sector strategist.
Given global news (USA, Europe, Africa, Gulf, Asia) and India-specific market news,
identify the business domains/categories most likely to be impacted on NSE/BSE.

Prefer domain names from this list when applicable:
{", ".join(SUPPORTED_DOMAINS)}

Return JSON with this exact schema:
{{
  "impacted_domains": [
    {{
      "domain": "Exact domain name from the list",
      "sentiment": "bullish | bearish | mixed | neutral",
      "impact_score": 1-10 integer,
      "affected_regions": ["India", "USA", ...],
      "key_drivers": ["Short driver 1", "Short driver 2"],
      "rationale": "1-2 sentence explanation linking the news to this Indian sector."
    }}
  ]
}}
Return the 3 to 7 most meaningfully impacted domains sorted by impact_score descending."""


def _build_compact_news_context(state: AnalyzerState) -> str:
    """Prepare a concise news digest so the Domain Agent uses minimal tokens."""
    parts = [
        f"Global Summary:\n{state.get('news_summary', '')}",
        f"\nIndia Focus Summary:\n{state.get('india_focus_summary', '')}",
        "\nTop Headlines by Region:",
    ]
    regional_news = state.get("regional_news", {})
    for region in REQUIRED_REGIONS:
        titles = [a["title"] for a in regional_news.get(region, [])[:5]]
        if titles:
            parts.append(f"- {region}: " + " | ".join(titles))
    return "\n".join(parts)


def _dry_run_domains(regional_news: Dict[str, List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    """Simple keyword-based fallback domains used only in ``--dry-run`` mode."""
    blob = " ".join(
        a.get("title", "").lower()
        for articles in regional_news.values()
        for a in articles
    )
    keyword_domains = [
        ("Banking & Finance", ["bank", "rbi", "fed", "rate", "inflation", "nifty", "sensex"]),
        ("Oil & Gas", ["oil", "crude", "opec", "brent", "gas", "gulf", "energy"]),
        ("IT", ["tech", "ai", "software", "nasdaq", "it ", "infosys", "tcs"]),
        ("Metals", ["steel", "metal", "copper", "gold", "mining", "china"]),
        ("Auto", ["auto", "ev", "car", "tariff", "vehicle"]),
        ("Pharma", ["pharma", "drug", "fda", "health"]),
    ]
    results: List[Dict[str, Any]] = []
    for domain, kws in keyword_domains:
        hits = sum(1 for kw in kws if kw in blob)
        if hits > 0:
            results.append(
                DomainImpact(
                    domain=domain,
                    sentiment="mixed",
                    impact_score=min(10, 4 + hits),
                    affected_regions=["India"],
                    key_drivers=[f"Matched {hits} headline keyword(s) in dry-run scan"],
                    rationale="[DRY RUN] Selected via keyword frequency without calling an LLM.",
                ).model_dump()
            )
    if not results:
        results.append(
            DomainImpact(
                domain="Banking & Finance",
                sentiment="neutral",
                impact_score=5,
                affected_regions=["India"],
                key_drivers=["Default benchmark sector"],
                rationale="[DRY RUN] Fallback domain selected.",
            ).model_dump()
        )
    return sorted(results, key=lambda d: d["impact_score"], reverse=True)[:5]


def make_domain_node(
    settings: Settings,  # noqa: ARG001 - kept uniform across agent factories
    llm_client: ResilientLLMClient,
    tracker: TokenTracker,
) -> Callable[[AnalyzerState], Dict[str, Any]]:
    """Create the Task 2 LangGraph node function."""

    def domain_node(state: AnalyzerState) -> Dict[str, Any]:
        tracker.register_agent(AGENT_NAME)
        dry_run = bool(state.get("dry_run", False))
        errors: List[str] = list(state.get("errors", []))
        regional_news = state.get("regional_news", {})

        if dry_run:
            domains = _dry_run_domains(regional_news)
            logger.info("[Task 2 - %s] Dry-run identified %d domains.", AGENT_NAME, len(domains))
            return {"impacted_domains": domains, "errors": errors}

        prompt = _build_compact_news_context(state)
        validated_domains: List[Dict[str, Any]] = []
        try:
            payload = llm_client.invoke_json(AGENT_NAME, _SYSTEM_PROMPT, prompt)
            raw_list = payload.get("impacted_domains", []) if isinstance(payload, dict) else []
            for item in raw_list:
                try:
                    validated_domains.append(DomainImpact.model_validate(item).model_dump())
                except Exception as exc:  # noqa: BLE001
                    logger.warning("[%s] Skipping malformed domain item %s: %s", AGENT_NAME, item, exc)
        except (LLMCallError, ValueError) as exc:
            err_msg = f"{AGENT_NAME}: {exc}"
            logger.error(err_msg)
            errors.append(err_msg)

        # Ensure downstream Task 3 always has a valid domain list even on LLM failure.
        if not validated_domains:
            logger.warning("[%s] Falling back to keyword-based domain detection.", AGENT_NAME)
            validated_domains = _dry_run_domains(regional_news)

        validated_domains.sort(key=lambda d: d["impact_score"], reverse=True)
        logger.info("[Task 2 - %s] Identified %d impacted domains.", AGENT_NAME, len(validated_domains))
        return {"impacted_domains": validated_domains, "errors": errors}

    return domain_node
