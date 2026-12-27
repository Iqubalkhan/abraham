"""Central configuration module for the Indian Stock Market Sentiment Analyzer.

Loads secrets and runtime tuning options from ``.env`` via ``python-dotenv``,
defines file paths, enforces LLM retry/timeout guardrails, and provides the
curated regional RSS feed URLs and supported Indian market domains.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

from dotenv import load_dotenv

# Resolve project root relative to this file (src/config.py -> project root).
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

# Load environment variables from .env without overriding already-exported vars.
load_dotenv(dotenv_path=PROJECT_ROOT / ".env", override=False)

# Default file system locations used across the pipeline.
DEFAULT_WATCHLIST_CSV: Path = PROJECT_ROOT / "mystocklist.csv"
DEFAULT_LATEST_STOCK_CSV: Path = PROJECT_ROOT / "latest_stock_list.csv"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
MYSTOCKS_SUBDIR: str = "mystocks"
ABRAHAM_STOCKS_SUBDIR: str = "Abraham stocks"

# Regions explicitly required by Task 1 (India prioritized for domestic impact).
REQUIRED_REGIONS: List[str] = [
    "USA",
    "Europe",
    "Africa",
    "Gulf",
    "Asia",
    "India",
]

# Business domains/categories recognized by Task 2 and mapped to NSE shares in Task 3.
SUPPORTED_DOMAINS: List[str] = [
    "Banking & Finance",
    "IT",
    "Oil & Gas",
    "Auto",
    "Pharma",
    "FMCG",
    "Metals",
    "Infrastructure",
    "Defence",
    "Power",
    "Telecom",
    "Chemicals",
    "Real Estate",
    "Aviation & Logistics",
    "Renewables",
]

# Curated, free, key-less RSS feeds per region. Multiple sources per region
# provide resilience when an individual publisher feed is slow or unavailable.
REGIONAL_RSS_FEEDS: Dict[str, List[str]] = {
    "USA": [
        "https://feeds.content.dowjones.io/public/rss/mw_topstories",
        "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=100003114",
        "https://news.google.com/rss/search?q=US+stock+market+OR+Federal+Reserve+economy&hl=en-US&gl=US&ceid=US:en",
    ],
    "Europe": [
        "https://feeds.bbci.co.uk/news/business/rss.xml",
        "https://news.google.com/rss/search?q=Europe+economy+OR+ECB+markets+stocks&hl=en-GB&gl=GB&ceid=GB:en",
    ],
    "Africa": [
        "https://allafrica.com/tools/headlines/rdf/business/headlines.rdf",
        "https://news.google.com/rss/search?q=Africa+economy+OR+trade+energy+mining&hl=en-US&gl=US&ceid=US:en",
    ],
    "Gulf": [
        "https://news.google.com/rss/search?q=Gulf+oil+OPEC+Middle+East+economy+business&hl=en-US&gl=US&ceid=US:en",
        "https://www.arabianbusiness.com/rss",
    ],
    "Asia": [
        "https://news.google.com/rss/search?q=Asia+stock+market+China+Japan+economy+trade&hl=en-US&gl=US&ceid=US:en",
        "https://feeds.bbci.co.uk/news/world/asia/rss.xml",
    ],
    "India": [
        "https://economictimes.indiatimes.com/markets/rssfeeds/1977021501.cms",
        "https://www.livemint.com/rss/markets",
        "https://www.business-standard.com/rss/markets-106.rss",
        "https://news.google.com/rss/search?q=Indian+stock+market+NSE+BSE+Nifty+Sensex+RBI&hl=en-IN&gl=IN&ceid=IN:en",
    ],
}

# Placeholder strings treated as "API key not configured".
_PLACEHOLDER_KEYS = {
    "",
    "your_gemini_api_key_here",
    "your_openai_api_key_here",
    "your_anthropic_api_key_here",
}


def _env_int(name: str, default: int, minimum: int = 0) -> int:
    """Safely parse an integer environment variable with a floor bound."""
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return max(minimum, int(raw))
    except ValueError:
        return default


def _env_float(name: str, default: float, minimum: float = 0.0) -> float:
    """Safely parse a float environment variable with a floor bound."""
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return max(minimum, float(raw))
    except ValueError:
        return default


def _default_model_for_provider(provider: str) -> str:
    """Return a sensible default model ID for each supported LangChain provider."""
    defaults = {
        "gemini": "gemini-3.5-flash-lite",
        "google": "gemini-3.5-flash-lite",
        "openai": "gpt-4o-mini",
        "anthropic": "claude-3-5-sonnet-latest",
    }
    return defaults.get(provider.lower(), "gemini-3.5-flash-lite")


@dataclass(frozen=True)
class Settings:
    """Immutable runtime settings resolved from environment variables."""

    llm_provider: str
    llm_model: str
    fallback_llm_provider: str
    fallback_llm_model: str
    google_api_key: str
    openai_api_key: str
    anthropic_api_key: str
    llm_max_retries: int
    llm_timeout_seconds: int
    llm_retry_backoff_seconds: float
    llm_temperature: float
    newsapi_key: str
    watchlist_csv: Path
    latest_stock_csv: Path
    reports_dir: Path

    def get_api_key(self, provider: str) -> str:
        """Return the configured API key for a provider, or empty string if unset."""
        key_map = {
            "gemini": self.google_api_key,
            "google": self.google_api_key,
            "openai": self.openai_api_key,
            "anthropic": self.anthropic_api_key,
        }
        key = key_map.get(provider.lower(), "").strip()
        return "" if key in _PLACEHOLDER_KEYS else key

    def has_primary_api_key(self) -> bool:
        """True if a non-placeholder API key is configured for the primary provider."""
        return bool(self.get_api_key(self.llm_provider))

    def has_fallback_llm(self) -> bool:
        """True if a fallback provider is configured and has a valid API key."""
        return bool(
            self.fallback_llm_provider
            and self.get_api_key(self.fallback_llm_provider)
        )


def load_settings(
    watchlist_csv: Path | None = None,
    latest_stock_csv: Path | None = None,
) -> Settings:
    """Build a ``Settings`` object from the current environment and optional CLI overrides."""
    provider = os.getenv("LLM_PROVIDER", "gemini").strip().lower() or "gemini"
    model = os.getenv("LLM_MODEL", "").strip() or _default_model_for_provider(provider)

    fallback_provider = os.getenv("FALLBACK_LLM_PROVIDER", "").strip().lower()
    fallback_model = (
        os.getenv("FALLBACK_LLM_MODEL", "").strip()
        or (_default_model_for_provider(fallback_provider) if fallback_provider else "")
    )

    return Settings(
        llm_provider=provider,
        llm_model=model,
        fallback_llm_provider=fallback_provider,
        fallback_llm_model=fallback_model,
        google_api_key=os.getenv("GOOGLE_API_KEY", "").strip(),
        openai_api_key=os.getenv("OPENAI_API_KEY", "").strip(),
        anthropic_api_key=os.getenv("ANTHROPIC_API_KEY", "").strip(),
        # Exact policy: retry only up to 3 times on failure; cap calls at 300s (5 minutes).
        llm_max_retries=min(_env_int("LLM_MAX_RETRIES", 3, minimum=0), 3),
        llm_timeout_seconds=_env_int("LLM_TIMEOUT_SECONDS", 300, minimum=1),
        llm_retry_backoff_seconds=_env_float("LLM_RETRY_BACKOFF_SECONDS", 2.0, minimum=0.0),
        llm_temperature=_env_float("LLM_TEMPERATURE", 0.2, minimum=0.0),
        newsapi_key=os.getenv("NEWSAPI_KEY", "").strip(),
        watchlist_csv=Path(watchlist_csv) if watchlist_csv else DEFAULT_WATCHLIST_CSV,
        latest_stock_csv=Path(latest_stock_csv) if latest_stock_csv else DEFAULT_LATEST_STOCK_CSV,
        reports_dir=REPORTS_DIR,
    )
