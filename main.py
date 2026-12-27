"""CLI entry point for the Indian Stock Market Sentiment Analyzer.

Examples:
    # Full AI-powered run (requires API key in .env)
    python main.py

    # Dry run (fetches live RSS + Yahoo Finance data & updates CSVs with 0 LLM tokens)
    python main.py --dry-run

    # Custom watchlist CSV and also include corporate updates for top domain stocks
    python main.py --watchlist mystocklist.csv --include-domain-updates
"""

from __future__ import annotations

import argparse
import logging
import uuid
from pathlib import Path
from typing import Any, Dict

import pandas as pd
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from src.config import (
    ABRAHAM_STOCKS_SUBDIR,
    DEFAULT_WATCHLIST_CSV,
    MYSTOCKS_SUBDIR,
    REPORTS_DIR,
    load_settings,
)
from src.data_sources import build_timestamped_csv_path, now_ist_iso
from src.graph import build_analyzer_graph
from src.llm_client import ResilientLLMClient
from src.token_tracker import TokenTracker

console = Console()


def parse_args() -> argparse.Namespace:
    """Define and parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Indian Stock Market Sentiment Analyzer (LangGraph + LangChain)"
    )
    parser.add_argument(
        "--watchlist",
        type=Path,
        default=DEFAULT_WATCHLIST_CSV,
        help="Path to mystocklist.csv input file (default: ./mystocklist.csv)",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=None,
        help=(
            "Optional custom path for latest_stock_list CSV. By default, saves to "
            "reports/<YYYY-MM-DD>/Abraham stocks/latest_stock_list_<timestamp>.csv"
        ),
    )
    parser.add_argument(
        "--max-news-per-region",
        type=int,
        default=8,
        help="Maximum headlines to collect per region (India gets +4 bonus items)",
    )
    parser.add_argument(
        "--include-domain-updates",
        action="store_true",
        help="Also fetch corporate updates for top 2 stocks in each newly impacted domain",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run data collection & CSV pipelines without calling any LLM (0 tokens burned)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable detailed debug logging",
    )
    return parser.parse_args()


def _configure_logging(verbose: bool) -> None:
    """Configure console logging format and verbosity."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def _save_analysis_reports(result: Dict[str, Any], reports_dir: Path) -> Dict[str, Path]:
    """Save prediction CSV and a full Markdown briefing under ``reports/``."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, Path] = {}

    predictions = result.get("predictions", [])
    if predictions:
        pred_csv = build_timestamped_csv_path(
            reports_dir,
            MYSTOCKS_SUBDIR,
            "predictions",
            result.get("timestamp_ist", ""),
        )
        pred_csv.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(predictions).to_csv(pred_csv, index=False, encoding="utf-8")
        paths["predictions_csv"] = pred_csv

    updates = result.get("corporate_updates", [])
    if updates:
        upd_csv = reports_dir / "corporate_updates.csv"
        pd.DataFrame(updates).to_csv(upd_csv, index=False, encoding="utf-8")
        paths["updates_csv"] = upd_csv

    md_lines = [
        f"# Indian Stock Market Sentiment Briefing — Run `{result.get('run_id', '')}`",
        "",
        f"- **Timestamp (IST):** {result.get('timestamp_ist', '')}",
        f"- **Dry Run:** {result.get('dry_run', False)}",
        "",
        "## 1. Global News Summary (Task 1)",
        result.get("news_summary", ""),
        "",
        "### India Focus",
        result.get("india_focus_summary", ""),
        "",
        "## 2. Impacted Business Domains (Task 2)",
        "| Domain | Sentiment | Impact | Regions | Rationale |",
        "|---|---|---:|---|---|",
    ]
    for dom in result.get("impacted_domains", []):
        regions = ", ".join(dom.get("affected_regions", []))
        md_lines.append(
            f"| {dom['domain']} | {dom['sentiment']} | {dom['impact_score']}/10 | "
            f"{regions} | {dom.get('rationale', '')} |"
        )

    md_lines.extend(
        [
            "",
            "## 3. Corporate Updates (Task 5)",
            "| Symbol | Dividend | Shareholder/Board Meeting | Upcoming Results | Results Quality |",
            "|---|---|---|---|---|",
        ]
    )
    for upd in updates:
        md_lines.append(
            f"| {upd['symbol']} | {upd.get('dividend_notice', '')} | "
            f"{upd.get('shareholder_meeting_notice', '')} | "
            f"{upd.get('upcoming_results_date', '')} | "
            f"{upd.get('quarterly_results_quality', '')} |"
        )

    md_lines.extend(
        [
            "",
            "## 4. Portfolio Predictions — mystocklist.csv (Task 4)",
            "| Symbol | Sector | Prediction | Confidence | Horizon | Rationale |",
            "|---|---|---|---:|---|---|",
        ]
    )
    for pred in predictions:
        md_lines.append(
            f"| {pred['symbol']} | {pred.get('sector', '')} | **{pred['prediction']}** | "
            f"{pred.get('confidence_pct', 0)}% | {pred.get('horizon', '')} | "
            f"{pred.get('rationale', '')} |"
        )

    md_lines.extend(
        [
            "",
            "> **Disclaimer:** Generated for informational and research purposes only. "
            "Not SEBI-registered investment advice.",
        ]
    )

    briefing_md = reports_dir / "market_sentiment_report.md"
    briefing_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    paths["briefing_md"] = briefing_md
    return paths


def _print_console_summary(result: Dict[str, Any], latest_csv: Path) -> None:
    """Render concise Rich tables summarizing domains, updates, predictions, and tokens."""
    console.print()
    console.print(
        Panel.fit(
            f"[bold cyan]Indian Stock Market Sentiment Analyzer[/bold cyan]\n"
            f"Run ID: [bold]{result.get('run_id')}[/bold] | "
            f"Time (IST): {result.get('timestamp_ist')}\n"
            f"Global: {result.get('news_summary', '')}\n"
            f"India:  {result.get('india_focus_summary', '')}",
            title="Task 1 — Global & India News",
        )
    )

    # Task 2 table
    dom_table = Table(title="Task 2 — Impacted Business Domains")
    dom_table.add_column("Domain", style="bold")
    dom_table.add_column("Sentiment")
    dom_table.add_column("Impact", justify="right")
    dom_table.add_column("Rationale")
    for dom in result.get("impacted_domains", []):
        dom_table.add_row(
            str(dom.get("domain", "")),
            str(dom.get("sentiment", "")),
            f"{dom.get('impact_score', 0)}/10",
            str(dom.get("rationale", "")),
        )
    console.print(dom_table)

    # Task 3 summary line
    appended = len(result.get("appended_stock_rows", []))
    console.print(
        f"[green]Task 3:[/green] Appended [bold]{appended}[/bold] top-10 share rows to [bold]{latest_csv}[/bold]\n"
    )

    # Task 5 table
    upd_table = Table(title="Task 5 — Latest Corporate Updates")
    upd_table.add_column("Symbol", style="bold")
    upd_table.add_column("Dividend")
    upd_table.add_column("Meeting")
    upd_table.add_column("Upcoming Results")
    upd_table.add_column("Quality")
    for upd in result.get("corporate_updates", []):
        upd_table.add_row(
            str(upd.get("symbol", "")),
            str(upd.get("dividend_notice", ""))[:40],
            str(upd.get("shareholder_meeting_notice", ""))[:40],
            str(upd.get("upcoming_results_date", "")),
            str(upd.get("quarterly_results_quality", "")),
        )
    console.print(upd_table)

    # Task 4 table
    pred_table = Table(title="Task 4 — mystocklist.csv Predictions (UP / FALL)")
    pred_table.add_column("Symbol", style="bold")
    pred_table.add_column("Sector")
    pred_table.add_column("Call")
    pred_table.add_column("Confidence", justify="right")
    pred_table.add_column("Rationale")
    for pred in result.get("predictions", []):
        direction = pred.get("prediction", "UP")
        color = "green" if direction == "UP" else "red"
        pred_table.add_row(
            str(pred.get("symbol", "")),
            str(pred.get("sector", "")),
            f"[{color}][bold]{direction}[/bold][/{color}]",
            f"{pred.get('confidence_pct', 0)}%",
            str(pred.get("rationale", ""))[:80],
        )
    console.print(pred_table)

    # Token Tracker table
    tok_report = result.get("token_report", {})
    tok_table = Table(title="Token Tracker Agent — Agent-wise & Total Tokens")
    tok_table.add_column("Agent", style="bold")
    tok_table.add_column("Calls", justify="right")
    tok_table.add_column("Retries", justify="right")
    tok_table.add_column("Timeouts", justify="right")
    tok_table.add_column("Fallbacks", justify="right")
    tok_table.add_column("Prompt", justify="right")
    tok_table.add_column("Completion", justify="right")
    tok_table.add_column("Total", justify="right")
    for agent in tok_report.get("agents", []):
        tok_table.add_row(
            str(agent["agent_name"]),
            str(agent["llm_calls"]),
            str(agent["retry_attempts"]),
            str(agent["timeout_count"]),
            str(agent["fallback_uses"]),
            f"{agent['prompt_tokens']:,}",
            f"{agent['completion_tokens']:,}",
            f"{agent['total_tokens']:,}",
        )
    totals = tok_report.get("totals", {})
    tok_table.add_row(
        "[bold]TOTAL[/bold]",
        f"[bold]{totals.get('total_llm_calls', 0)}[/bold]",
        f"[bold]{totals.get('total_retry_attempts', 0)}[/bold]",
        f"[bold]{totals.get('total_timeouts', 0)}[/bold]",
        f"[bold]{totals.get('total_fallback_uses', 0)}[/bold]",
        f"[bold]{totals.get('total_prompt_tokens', 0):,}[/bold]",
        f"[bold]{totals.get('total_completion_tokens', 0):,}[/bold]",
        f"[bold cyan]{totals.get('total_tokens', 0):,}[/bold cyan]",
    )
    console.print(tok_table)

    if result.get("errors"):
        console.print("[yellow]Warnings / Non-fatal Errors:[/yellow]")
        for err in result["errors"]:
            console.print(f"  - {err}")


def main() -> None:
    """Bootstrap configuration, compile LangGraph, execute analysis, and print reports."""
    args = parse_args()
    _configure_logging(args.verbose)

    run_id = uuid.uuid4().hex[:8]
    timestamp_ist = now_ist_iso()

    output_csv = args.output_csv or build_timestamped_csv_path(
        REPORTS_DIR,
        ABRAHAM_STOCKS_SUBDIR,
        "latest_stock_list",
        timestamp_ist,
    )

    settings = load_settings(
        watchlist_csv=args.watchlist,
        latest_stock_csv=output_csv,
    )

    # Auto-switch to informative error if user forgot to set an API key.
    if not args.dry_run and not settings.has_primary_api_key():
        console.print(
            f"[bold red]Missing API key[/bold red] for provider "
            f"[bold]{settings.llm_provider}[/bold] in `.env`.\n"
            f"Add your key to `.env` (never commit it!), or run with [bold]--dry-run[/bold] "
            f"to test news fetching, CSV appending, and corporate data with 0 tokens."
        )
        raise SystemExit(1)

    tracker = TokenTracker(run_id=run_id)
    llm_client = ResilientLLMClient(settings=settings, tracker=tracker)
    graph = build_analyzer_graph(settings=settings, llm_client=llm_client, tracker=tracker)

    initial_state = {
        "run_id": run_id,
        "timestamp_ist": timestamp_ist,
        "dry_run": args.dry_run,
        "max_news_per_region": max(1, args.max_news_per_region),
        "include_domain_updates": args.include_domain_updates,
        "errors": [],
    }

    console.print(
        f"[bold]Starting run {run_id}[/bold] | provider={settings.llm_provider}/{settings.llm_model} | "
        f"max_retries={settings.llm_max_retries} | timeout={settings.llm_timeout_seconds}s | "
        f"dry_run={args.dry_run}"
    )

    result = graph.invoke(initial_state)
    saved = _save_analysis_reports(result, settings.reports_dir)
    _print_console_summary(result, settings.latest_stock_csv)

    console.print(
        f"\n[dim]Saved predictions:[/dim] {saved.get('predictions_csv')}  |  "
        f"[dim]Saved latest stocks:[/dim] {settings.latest_stock_csv}\n"
        f"[dim]Saved briefing:[/dim] {saved.get('briefing_md')}  |  "
        f"[dim]Token report:[/dim] {settings.reports_dir / 'token_usage_report.md'}"
    )


if __name__ == "__main__":
    main()
