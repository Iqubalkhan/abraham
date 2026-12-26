"""Resilient LangChain LLM client with retry, timeout cancellation, fallback, and token tracking.

Key guarantees enforced by this module:
1. **Exact 3-retry policy on failure**: Underlying LangChain SDK auto-retries are
   disabled (``max_retries=0``). An LLM call runs once; ONLY if it fails do we
   retry up to ``max_retries`` (default/max: 3) times with exponential backoff.
2. **Hard 5-minute (300s) timeout cancellation**: Enforced at both the provider
   HTTP client level AND via a ``ThreadPoolExecutor`` ``future.result(timeout=300)``
   guard so stalled calls cancel reliably on Windows.
3. **Optional fallback provider/model**: If the primary LLM still fails after
   3 retries and a fallback provider/key is configured in ``.env``, execution
   switches to the fallback LLM using the same timeout & retry limits.
4. **Automatic token accounting**: Prompt, completion, and total tokens (plus
   retries, timeouts, failures, fallbacks, and elapsed time) are logged into
   ``TokenTracker`` for every agent call.
"""

from __future__ import annotations

import json
import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from typing import Any, Callable, Dict, Tuple

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from src.config import Settings
from src.token_tracker import TokenTracker

logger = logging.getLogger(__name__)


class LLMCallError(RuntimeError):
    """Raised when an LLM call fails after exhausting retries and any fallback."""


def extract_token_usage(message: Any) -> Tuple[int, int, int]:
    """Extract ``(prompt_tokens, completion_tokens, total_tokens)`` from a LangChain AIMessage.

    Supports both LangChain's normalized ``usage_metadata`` dict and provider-specific
    ``response_metadata`` shapes (OpenAI, Gemini, Anthropic).
    """
    prompt = 0
    completion = 0
    total = 0

    usage = getattr(message, "usage_metadata", None)
    if isinstance(usage, dict):
        prompt = int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
        completion = int(usage.get("output_tokens") or usage.get("completion_tokens") or 0)
        total = int(usage.get("total_tokens") or (prompt + completion))
        return prompt, completion, total

    resp_meta = getattr(message, "response_metadata", None)
    if isinstance(resp_meta, dict):
        token_usage = resp_meta.get("token_usage") or resp_meta.get("usage") or {}
        if isinstance(token_usage, dict):
            prompt = int(
                token_usage.get("prompt_tokens")
                or token_usage.get("input_tokens")
                or token_usage.get("prompt_token_count")
                or 0
            )
            completion = int(
                token_usage.get("completion_tokens")
                or token_usage.get("output_tokens")
                or token_usage.get("candidates_token_count")
                or 0
            )
            total = int(
                token_usage.get("total_tokens")
                or token_usage.get("total_token_count")
                or (prompt + completion)
            )
    return prompt, completion, total


def extract_text_content(message: Any) -> str:
    """Safely convert a LangChain ``AIMessage.content`` (string or content blocks) to text."""
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
        return "\n".join(parts).strip()
    return str(content).strip()


def parse_json_payload(raw_text: str) -> Any:
    """Parse JSON from an LLM response, stripping optional Markdown code fences."""
    cleaned = raw_text.strip()

    # Handle ```json ... ``` or ``` ... ``` wrappers returned by many models.
    fenced = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, re.IGNORECASE)
    if fenced:
        cleaned = fenced.group(1).strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        # Attempt recovery by locating the outermost JSON object or array.
        obj_start, obj_end = cleaned.find("{"), cleaned.rfind("}")
        arr_start, arr_end = cleaned.find("["), cleaned.rfind("]")
        candidates = []
        if obj_start != -1 and obj_end > obj_start:
            candidates.append((obj_start, cleaned[obj_start : obj_end + 1]))
        if arr_start != -1 and arr_end > arr_start:
            candidates.append((arr_start, cleaned[arr_start : arr_end + 1]))
        for _, snippet in sorted(candidates, key=lambda pair: pair[0]):
            try:
                return json.loads(snippet)
            except json.JSONDecodeError:
                continue
        raise ValueError(f"Could not parse valid JSON from LLM response: {raw_text[:200]}")


def build_chat_model(
    provider: str,
    model: str,
    api_key: str,
    *,
    temperature: float,
    timeout_seconds: int,
) -> BaseChatModel:
    """Instantiate a LangChain chat model with SDK retries disabled (``max_retries=0``)."""
    normalized = provider.strip().lower()

    if normalized in {"gemini", "google"}:
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=model,
            google_api_key=api_key,
            temperature=temperature,
            timeout=timeout_seconds,
            max_retries=0,
        )

    if normalized == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=model,
            api_key=api_key,
            temperature=temperature,
            timeout=timeout_seconds,
            max_retries=0,
        )

    if normalized == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(
            model=model,
            api_key=api_key,
            temperature=temperature,
            timeout=timeout_seconds,
            max_retries=0,
        )

    raise ValueError(
        f"Unsupported LLM_PROVIDER '{provider}'. Choose one of: gemini, openai, anthropic."
    )


class ResilientLLMClient:
    """Wrapper around primary/fallback LangChain chat models with exact retry & timeout policies."""

    def __init__(
        self,
        settings: Settings,
        tracker: TokenTracker,
        *,
        primary_model: BaseChatModel | None = None,
        fallback_model: BaseChatModel | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.settings = settings
        self.tracker = tracker
        self._sleep = sleep_fn
        self.max_retries = settings.llm_max_retries
        self.timeout_seconds = settings.llm_timeout_seconds
        self.backoff_seconds = settings.llm_retry_backoff_seconds

        # Allow injecting mock models in unit tests without hitting real APIs.
        self._primary_model = primary_model
        self._fallback_model = fallback_model
        self._primary_label = f"{settings.llm_provider}/{settings.llm_model}"
        self._fallback_label = (
            f"{settings.fallback_llm_provider}/{settings.fallback_llm_model}"
            if settings.fallback_llm_provider
            else ""
        )

    def _get_primary_model(self) -> BaseChatModel:
        """Lazily construct the primary LangChain model on first real invocation."""
        if self._primary_model is None:
            api_key = self.settings.get_api_key(self.settings.llm_provider)
            if not api_key:
                raise LLMCallError(
                    f"Missing API key for primary LLM provider '{self.settings.llm_provider}'. "
                    "Set it in your .env file (or run with --dry-run)."
                )
            self._primary_model = build_chat_model(
                self.settings.llm_provider,
                self.settings.llm_model,
                api_key,
                temperature=self.settings.llm_temperature,
                timeout_seconds=self.timeout_seconds,
            )
        return self._primary_model

    def _get_fallback_model(self) -> BaseChatModel | None:
        """Lazily construct the optional fallback LangChain model if configured."""
        if self._fallback_model is not None:
            return self._fallback_model
        if not self.settings.has_fallback_llm():
            return None
        api_key = self.settings.get_api_key(self.settings.fallback_llm_provider)
        self._fallback_model = build_chat_model(
            self.settings.fallback_llm_provider,
            self.settings.fallback_llm_model,
            api_key,
            temperature=self.settings.llm_temperature,
            timeout_seconds=self.timeout_seconds,
        )
        return self._fallback_model

    def _invoke_with_timeout(self, model: BaseChatModel, messages: list[Any]) -> AIMessage:
        """Execute ``model.invoke`` inside a worker thread cancelled after ``timeout_seconds``.

        Using ``wait=False`` on executor shutdown ensures a stalled HTTP call does not
        block the main thread beyond the configured 5-minute (300s) ceiling.
        """
        executor = ThreadPoolExecutor(max_workers=1)
        future = executor.submit(model.invoke, messages)
        try:
            return future.result(timeout=self.timeout_seconds)
        except FutureTimeoutError as exc:
            future.cancel()
            raise TimeoutError(
                f"LLM call cancelled after exceeding timeout of {self.timeout_seconds}s (5 min limit)."
            ) from exc
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

    def _run_model_with_retries(
        self,
        agent_name: str,
        model: BaseChatModel,
        model_label: str,
        messages: list[Any],
        *,
        is_fallback: bool,
    ) -> Tuple[str | None, int, bool, str]:
        """Run one model: initial attempt + up to ``max_retries`` retries ONLY on failure.

        Returns ``(text_or_none, retries_used, timed_out_any, last_error_message)``.
        """
        total_attempts = 1 + self.max_retries  # 1 initial + max 3 retries = max 4 total
        retries_used = 0
        timed_out_any = False
        last_error = ""
        prompt_tokens_acc = 0
        completion_tokens_acc = 0
        total_tokens_acc = 0
        call_start = time.monotonic()

        for attempt in range(1, total_attempts + 1):
            is_retry = attempt > 1
            if is_retry:
                retries_used += 1
                backoff = self.backoff_seconds * (2 ** (retries_used - 1))
                logger.warning(
                    "[%s] %s retry %d/%d after failure (waiting %.1fs): %s",
                    agent_name,
                    model_label,
                    retries_used,
                    self.max_retries,
                    backoff,
                    last_error,
                )
                if backoff > 0:
                    self._sleep(backoff)

            try:
                response = self._invoke_with_timeout(model, messages)
                p_tok, c_tok, t_tok = extract_token_usage(response)
                prompt_tokens_acc += p_tok
                completion_tokens_acc += c_tok
                total_tokens_acc += t_tok
                text = extract_text_content(response)
                elapsed = time.monotonic() - call_start

                self.tracker.record_call(
                    agent_name,
                    provider_model=model_label,
                    prompt_tokens=prompt_tokens_acc,
                    completion_tokens=completion_tokens_acc,
                    total_tokens=total_tokens_acc,
                    elapsed_seconds=elapsed,
                    success=True,
                    retry_attempts=retries_used,
                    timed_out=timed_out_any,
                    used_fallback=is_fallback,
                )
                return text, retries_used, timed_out_any, ""

            except TimeoutError as exc:
                timed_out_any = True
                last_error = str(exc)
                logger.error(
                    "[%s] %s attempt %d/%d timed out: %s",
                    agent_name,
                    model_label,
                    attempt,
                    total_attempts,
                    last_error,
                )
            except Exception as exc:  # noqa: BLE001 - capture all provider/network failures
                last_error = f"{type(exc).__name__}: {exc}"
                logger.error(
                    "[%s] %s attempt %d/%d failed: %s",
                    agent_name,
                    model_label,
                    attempt,
                    total_attempts,
                    last_error,
                )

        # All attempts (initial + max 3 retries) failed — record failure telemetry.
        elapsed = time.monotonic() - call_start
        self.tracker.record_call(
            agent_name,
            provider_model=model_label,
            prompt_tokens=prompt_tokens_acc,
            completion_tokens=completion_tokens_acc,
            total_tokens=total_tokens_acc,
            elapsed_seconds=elapsed,
            success=False,
            retry_attempts=retries_used,
            timed_out=timed_out_any,
            used_fallback=is_fallback,
        )
        return None, retries_used, timed_out_any, last_error

    def invoke_text(self, agent_name: str, system_prompt: str, user_prompt: str) -> str:
        """Invoke the LLM and return plain text with retries, timeout cancellation, and fallback."""
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]

        # 1. Try primary LLM (initial attempt + up to 3 retries only on failure).
        primary = self._get_primary_model()
        text, _, _, primary_err = self._run_model_with_retries(
            agent_name,
            primary,
            self._primary_label,
            messages,
            is_fallback=False,
        )
        if text is not None:
            return text

        # 2. If primary exhausted retries, attempt optional fallback LLM.
        fallback = self._get_fallback_model()
        if fallback is not None:
            logger.warning(
                "[%s] Primary LLM failed after %d retries. Switching to fallback %s.",
                agent_name,
                self.max_retries,
                self._fallback_label,
            )
            fb_text, _, _, fb_err = self._run_model_with_retries(
                agent_name,
                fallback,
                self._fallback_label,
                messages,
                is_fallback=True,
            )
            if fb_text is not None:
                return fb_text
            raise LLMCallError(
                f"[{agent_name}] Primary ({self._primary_label}) failed: {primary_err} | "
                f"Fallback ({self._fallback_label}) failed: {fb_err}"
            )

        raise LLMCallError(
            f"[{agent_name}] Primary ({self._primary_label}) failed after "
            f"{self.max_retries} retries: {primary_err}"
        )

    def invoke_json(self, agent_name: str, system_prompt: str, user_prompt: str) -> Any:
        """Invoke the LLM expecting JSON output and parse it into Python dict/list."""
        json_guard = (
            "\n\nIMPORTANT: Respond with valid JSON ONLY. "
            "Do not include commentary outside the JSON."
        )
        raw = self.invoke_text(agent_name, system_prompt + json_guard, user_prompt)
        return parse_json_payload(raw)
