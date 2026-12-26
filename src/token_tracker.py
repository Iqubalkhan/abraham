"""Token Tracking Telemetry store for the Token Tracker Agent.

Tracks exact prompt/input tokens, completion/output tokens, total tokens,
LLM call counts, retry attempts, failures, timeouts, fallback switches, and
cumulative latency **per agent** and as an **overall pipeline total**.
"""

from __future__ import annotations

import json
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List

from src.state import AgentTokenStats

# Indian Standard Time offset (UTC+05:30).
IST = timezone(timedelta(hours=5, minutes=30))


class TokenTracker:
    """Thread-safe accumulator for agent-wise and total LLM token usage."""

    def __init__(self, run_id: str) -> None:
        self.run_id = run_id
        self.started_at_ist = datetime.now(IST).isoformat(timespec="seconds")
        self._lock = threading.Lock()
        self._agents: Dict[str, AgentTokenStats] = {}

    def _get_or_create(self, agent_name: str) -> AgentTokenStats:
        """Fetch the stats bucket for ``agent_name`` (caller must hold ``_lock``)."""
        if agent_name not in self._agents:
            self._agents[agent_name] = AgentTokenStats(agent_name=agent_name)
        return self._agents[agent_name]

    def record_call(
        self,
        agent_name: str,
        *,
        provider_model: str,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        total_tokens: int = 0,
        elapsed_seconds: float = 0.0,
        success: bool = True,
        retry_attempts: int = 0,
        timed_out: bool = False,
        used_fallback: bool = False,
    ) -> None:
        """Record telemetry for one logical LLM invocation performed by an agent."""
        # Normalize total tokens if provider only returned prompt + completion counts.
        computed_total = total_tokens if total_tokens > 0 else (prompt_tokens + completion_tokens)

        with self._lock:
            stats = self._get_or_create(agent_name)
            stats.llm_calls += 1
            if success:
                stats.successful_calls += 1
            else:
                stats.failed_calls += 1
            stats.retry_attempts += max(0, retry_attempts)
            if timed_out:
                stats.timeout_count += 1
            if used_fallback:
                stats.fallback_uses += 1
            stats.prompt_tokens += max(0, int(prompt_tokens))
            stats.completion_tokens += max(0, int(completion_tokens))
            stats.total_tokens += max(0, int(computed_total))
            stats.total_elapsed_seconds += max(0.0, float(elapsed_seconds))
            if provider_model and provider_model not in stats.models_used:
                stats.models_used.append(provider_model)

    def register_agent(self, agent_name: str) -> None:
        """Ensure an agent appears in the report even if it executed in dry-run mode."""
        with self._lock:
            self._get_or_create(agent_name)

    def build_report(self) -> Dict[str, Any]:
        """Return a serializable dictionary with agent-wise and total token usage."""
        with self._lock:
            agent_list: List[Dict[str, Any]] = [
                stats.model_dump() for stats in self._agents.values()
            ]

        totals = {
            "total_llm_calls": sum(a["llm_calls"] for a in agent_list),
            "total_successful_calls": sum(a["successful_calls"] for a in agent_list),
            "total_failed_calls": sum(a["failed_calls"] for a in agent_list),
            "total_retry_attempts": sum(a["retry_attempts"] for a in agent_list),
            "total_timeouts": sum(a["timeout_count"] for a in agent_list),
            "total_fallback_uses": sum(a["fallback_uses"] for a in agent_list),
            "total_prompt_tokens": sum(a["prompt_tokens"] for a in agent_list),
            "total_completion_tokens": sum(a["completion_tokens"] for a in agent_list),
            "total_tokens": sum(a["total_tokens"] for a in agent_list),
            "total_elapsed_seconds": round(
                sum(a["total_elapsed_seconds"] for a in agent_list), 2
            ),
        }

        return {
            "run_id": self.run_id,
            "started_at_ist": self.started_at_ist,
            "generated_at_ist": datetime.now(IST).isoformat(timespec="seconds"),
            "agents": agent_list,
            "totals": totals,
        }

    def render_markdown(self, report: Dict[str, Any] | None = None) -> str:
        """Format the token usage report as a clean GitHub-Flavored Markdown table."""
        data = report or self.build_report()
        lines = [
            f"# Token Usage Report — Run `{data['run_id']}`",
            "",
            f"- **Started (IST):** {data['started_at_ist']}",
            f"- **Generated (IST):** {data['generated_at_ist']}",
            "",
            "| Agent | Calls | OK | Failed | Retries | Timeouts | Fallbacks | Prompt Tokens | Completion Tokens | Total Tokens | Elapsed (s) | Models |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
        for a in data["agents"]:
            models = ", ".join(a["models_used"]) if a["models_used"] else "-"
            lines.append(
                f"| `{a['agent_name']}` | {a['llm_calls']} | {a['successful_calls']} | "
                f"{a['failed_calls']} | {a['retry_attempts']} | {a['timeout_count']} | "
                f"{a['fallback_uses']} | {a['prompt_tokens']:,} | {a['completion_tokens']:,} | "
                f"{a['total_tokens']:,} | {a['total_elapsed_seconds']:.2f} | {models} |"
            )

        t = data["totals"]
        lines.append(
            f"| **TOTAL** | **{t['total_llm_calls']}** | **{t['total_successful_calls']}** | "
            f"**{t['total_failed_calls']}** | **{t['total_retry_attempts']}** | "
            f"**{t['total_timeouts']}** | **{t['total_fallback_uses']}** | "
            f"**{t['total_prompt_tokens']:,}** | **{t['total_completion_tokens']:,}** | "
            f"**{t['total_tokens']:,}** | **{t['total_elapsed_seconds']:.2f}** | - |"
        )
        return "\n".join(lines) + "\n"

    def save_reports(self, reports_dir: Path) -> Dict[str, Path]:
        """Persist token telemetry as both JSON and Markdown under ``reports_dir``."""
        reports_dir.mkdir(parents=True, exist_ok=True)
        report = self.build_report()

        json_path = reports_dir / "token_usage_report.json"
        md_path = reports_dir / "token_usage_report.md"

        json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        md_path.write_text(self.render_markdown(report), encoding="utf-8")

        return {"json": json_path, "markdown": md_path}
