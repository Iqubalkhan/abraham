"""Shared Pydantic schemas and LangGraph state definition.

Every agent node reads from and writes structured dictionaries conforming to
these schemas so outputs are validated, predictable, and easy to export as
CSV, JSON, or Markdown reports.
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, TypedDict

from pydantic import BaseModel, Field

SentimentLabel = Literal["bullish", "bearish", "mixed", "neutral"]
PredictionDirection = Literal["UP", "FALL"]
ResultsQuality = Literal["better", "worse", "inline", "upcoming", "unknown"]


class NewsArticle(BaseModel):
    """Normalized news article gathered from a regional RSS feed or NewsAPI."""

    region: str
    title: str
    summary: str = ""
    source: str = ""
    url: str = ""
    published: str = ""


class DomainImpact(BaseModel):
    """Output of Task 2: a business domain impacted by the collected news."""

    domain: str
    sentiment: SentimentLabel = "neutral"
    impact_score: int = Field(default=5, ge=1, le=10)
    affected_regions: List[str] = Field(default_factory=list)
    key_drivers: List[str] = Field(default_factory=list)
    rationale: str = ""


class StockRow(BaseModel):
    """Output of Task 3: one row appended to ``latest_stock_list.csv``."""

    run_id: str
    timestamp_ist: str
    domain: str
    sentiment: str
    impact_score: int
    rank: int
    symbol: str
    company_name: str
    last_price: float | None = None
    change_1d_pct: float | None = None
    change_5d_pct: float | None = None
    market_cap_cr: float | None = None
    relevance_note: str = ""


class CorporateUpdate(BaseModel):
    """Output of Task 5: corporate events & earnings updates for one stock."""

    symbol: str
    company_name: str = ""
    dividend_notice: str = "None detected"
    shareholder_meeting_notice: str = "None detected"
    upcoming_results_date: str = "Unknown"
    quarterly_results_quality: ResultsQuality = "unknown"
    results_summary: str = ""
    other_material_updates: List[str] = Field(default_factory=list)
    source_headlines: List[str] = Field(default_factory=list)


class StockPrediction(BaseModel):
    """Output of Task 4: directional UP/FALL forecast for a watchlist stock."""

    symbol: str
    company_name: str = ""
    sector: str = ""
    prediction: PredictionDirection = "UP"
    confidence_pct: int = Field(default=50, ge=0, le=100)
    horizon: str = "1-5 trading days"
    key_catalysts: List[str] = Field(default_factory=list)
    key_risks: List[str] = Field(default_factory=list)
    rationale: str = ""


class AgentTokenStats(BaseModel):
    """Token and reliability telemetry recorded for a single agent."""

    agent_name: str
    llm_calls: int = 0
    successful_calls: int = 0
    failed_calls: int = 0
    retry_attempts: int = 0
    timeout_count: int = 0
    fallback_uses: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    total_elapsed_seconds: float = 0.0
    models_used: List[str] = Field(default_factory=list)


class AnalyzerState(TypedDict, total=False):
    """Shared state dictionary passed between every LangGraph node."""

    run_id: str
    timestamp_ist: str
    dry_run: bool
    max_news_per_region: int
    include_domain_updates: bool

    # Task 1 outputs
    regional_news: Dict[str, List[Dict[str, Any]]]
    news_summary: str
    india_focus_summary: str

    # Task 2 outputs
    impacted_domains: List[Dict[str, Any]]

    # Task 3 outputs
    top_stocks_by_domain: Dict[str, List[Dict[str, Any]]]
    appended_stock_rows: List[Dict[str, Any]]

    # Task 5 outputs (executed prior to Task 4 to enrich predictions)
    corporate_updates: List[Dict[str, Any]]

    # Task 4 outputs
    watchlist_stocks: List[Dict[str, Any]]
    predictions: List[Dict[str, Any]]

    # Token Tracker Agent outputs
    token_report: Dict[str, Any]

    # Non-fatal warnings/errors collected during execution
    errors: List[str]
