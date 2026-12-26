"""Token Tracker Agent.

Final LangGraph node that consolidates agent-wise and total token usage
recorded throughout the run (prompt tokens, completion tokens, total tokens,
call counts, retries, timeouts, fallback switches, and elapsed time) and saves
both JSON and Markdown telemetry reports under ``reports/``.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict

from src.config import Settings
from src.state import AnalyzerState
from src.token_tracker import TokenTracker

logger = logging.getLogger(__name__)

AGENT_NAME = "token_tracker_agent"


def make_tracker_node(
    settings: Settings,
    tracker: TokenTracker,
) -> Callable[[AnalyzerState], Dict[str, Any]]:
    """Create the Token Tracker LangGraph node function."""

    def tracker_node(state: AnalyzerState) -> Dict[str, Any]:  # noqa: ARG001
        report = tracker.build_report()
        saved_paths = tracker.save_reports(settings.reports_dir)
        totals = report["totals"]

        logger.info(
            "[%s] Total tokens burned: %d (prompt=%d, completion=%d, calls=%d, retries=%d, timeouts=%d, fallbacks=%d). Reports: %s",
            AGENT_NAME,
            totals["total_tokens"],
            totals["total_prompt_tokens"],
            totals["total_completion_tokens"],
            totals["total_llm_calls"],
            totals["total_retry_attempts"],
            totals["total_timeouts"],
            totals["total_fallback_uses"],
            saved_paths["markdown"],
        )
        return {"token_report": report}

    return tracker_node
