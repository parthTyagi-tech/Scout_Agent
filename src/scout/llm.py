"""Switchable LangChain LLM factories and per-model usage tracking.

Uses ``langchain.chat_models.init_chat_model`` so switching providers or mixing
providers per tier only requires updating ``.env``.

Tier roles (Override Rule 4):
- ``get_cheap_llm()``: guards, clarity check, location/currency resolution,
  tool calling, per-posting extraction, salary normalisation, skill merging.
- ``get_llm()``: main model used exclusively for writing the final brief.
- ``get_fallback_llm()``: fallback when structured output fails after retries.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from threading import Lock
from typing import Any

from langchain.chat_models import init_chat_model
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models import BaseChatModel
from langchain_core.outputs import LLMResult

from scout import config


@dataclass
class ModelUsageStats:
    """Accumulated call and token counts for one model tier/name."""

    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    role: str = "unknown"


class ModelUsageTracker(BaseCallbackHandler):
    """Thread-safe callback handler counting Adzuna and per-role LLM calls and tokens."""

    def __init__(self) -> None:
        super().__init__()
        self._lock = Lock()
        self._stats: dict[str, ModelUsageStats] = {}
        self._run_model_map: dict[str, str] = {}
        self._run_role_map: dict[str, str] = {}
        self._role_calls: dict[str, int] = {
            "cheap": 0,
            "main": 0,
            "fallback": 0,
            "unknown": 0,
        }
        self._adzuna_calls: int = 0
        self._fallback_events: list[dict[str, Any]] = []

    @staticmethod
    def _resolve_role_for_model(model_name: str) -> str:
        """Map a concrete model identifier to its configured Scout tier role."""
        if model_name == config.CHEAP_LLM_MODEL:
            return "cheap"
        if model_name == config.LLM_MODEL:
            return "main"
        if model_name == config.FALLBACK_LLM_MODEL:
            return "fallback"
        return "unknown"

    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[Any]],
        *,
        run_id: Any,
        **kwargs: Any,
    ) -> None:
        invocation_params = kwargs.get("invocation_params") or {}
        model_name = (
            invocation_params.get("model")
            or invocation_params.get("model_name")
            or (serialized.get("kwargs") or {}).get("model")
            or "unknown"
        )
        explicit_role = kwargs.get("explicit_role")
        with self._lock:
            self._run_model_map[str(run_id)] = str(model_name)
            if isinstance(explicit_role, str) and explicit_role:
                self._run_role_map[str(run_id)] = explicit_role

    def on_llm_end(
        self,
        response: LLMResult,
        *,
        run_id: Any,
        **kwargs: Any,
    ) -> None:
        model_name = self._extract_model_name(response, run_id)
        explicit_role = kwargs.get("explicit_role")
        with self._lock:
            mapped_role = self._run_role_map.pop(str(run_id), None)
        role = (
            explicit_role
            or mapped_role
            or self._resolve_role_for_model(model_name)
        )
        input_tokens, output_tokens, total_tokens = self._extract_tokens(response)

        with self._lock:
            entry = self._stats.setdefault(model_name, ModelUsageStats(role=role))
            if entry.role == "unknown" and role != "unknown":
                entry.role = role
            entry.calls += 1
            entry.input_tokens += input_tokens
            entry.output_tokens += output_tokens
            entry.total_tokens += total_tokens
            self._role_calls[role] = self._role_calls.get(role, 0) + 1
            live_line = self._format_live_counter_locked(label=f"{role}:{model_name}")
        print(live_line, flush=True)

    def _extract_model_name(self, response: LLMResult, run_id: Any) -> str:
        llm_output = response.llm_output or {}
        if isinstance(llm_output, dict):
            for key in ("model_name", "model"):
                if llm_output.get(key):
                    return str(llm_output[key])
        with self._lock:
            return self._run_model_map.pop(str(run_id), "unknown")

    @staticmethod
    def _extract_tokens(response: LLMResult) -> tuple[int, int, int]:
        input_tokens = 0
        output_tokens = 0
        total_tokens = 0

        for gen_list in response.generations:
            for gen in gen_list:
                message = getattr(gen, "message", None)
                usage = getattr(message, "usage_metadata", None) if message else None
                if isinstance(usage, dict):
                    input_tokens += int(usage.get("input_tokens", 0) or 0)
                    output_tokens += int(usage.get("output_tokens", 0) or 0)
                    total_tokens += int(usage.get("total_tokens", 0) or 0)

        if total_tokens == 0 and isinstance(response.llm_output, dict):
            token_usage = response.llm_output.get("token_usage") or {}
            if isinstance(token_usage, dict):
                input_tokens = int(token_usage.get("prompt_tokens", 0) or 0)
                output_tokens = int(token_usage.get("completion_tokens", 0) or 0)
                total_tokens = int(
                    token_usage.get("total_tokens", input_tokens + output_tokens) or 0
                )

        if total_tokens == 0:
            total_tokens = input_tokens + output_tokens

        return input_tokens, output_tokens, total_tokens

    def snapshot(self) -> dict[str, ModelUsageStats]:
        """Return a shallow copy of current per-model stats."""
        with self._lock:
            return {
                name: ModelUsageStats(
                    calls=s.calls,
                    input_tokens=s.input_tokens,
                    output_tokens=s.output_tokens,
                    total_tokens=s.total_tokens,
                    role=s.role,
                )
                for name, s in self._stats.items()
            }

    def total_calls(self) -> int:
        """Return total LLM calls across all models in this tracker."""
        with self._lock:
            return sum(s.calls for s in self._stats.values())

    def calls_for_role(self, role: str) -> int:
        """Return recorded LLM calls for a specific tier role (cheap, main, fallback)."""
        with self._lock:
            return int(self._role_calls.get(role, 0))

    def adzuna_calls(self) -> int:
        """Return recorded Adzuna API HTTP calls in the current run."""
        with self._lock:
            return self._adzuna_calls

    def record_adzuna_call(self) -> int:
        """Increment and return the Adzuna API call counter, printing live usage."""
        with self._lock:
            self._adzuna_calls += 1
            live_line = self._format_live_counter_locked(label="adzuna")
            count = self._adzuna_calls
        print(live_line, flush=True)
        return count

    def record_fallback_event(
        self,
        *,
        schema_or_node: str,
        exception_type: str,
        status_code: int | None,
        reason_code: str,
        primary_model: str = "",
        fallback_model: str = "",
    ) -> None:
        """Record a structured fallback trigger classified by exception type and HTTP status."""
        with self._lock:
            self._fallback_events.append(
                {
                    "schema_or_node": schema_or_node,
                    "exception_type": exception_type,
                    "status_code": status_code,
                    "reason_code": reason_code,
                    "primary_model": primary_model,
                    "fallback_model": fallback_model,
                }
            )

    def fallback_events(self) -> list[dict[str, Any]]:
        """Return a copy of recorded fallback trigger events."""
        with self._lock:
            return [dict(ev) for ev in self._fallback_events]

    def role_summary(self) -> dict[str, int]:
        """Return per-role call counts alongside Adzuna API calls."""
        with self._lock:
            return {
                "cheap": int(self._role_calls.get("cheap", 0)),
                "main": int(self._role_calls.get("main", 0)),
                "fallback": int(self._role_calls.get("fallback", 0)),
                "unknown": int(self._role_calls.get("unknown", 0)),
                "adzuna": int(self._adzuna_calls),
            }

    def _format_live_counter_locked(self, label: str = "") -> str:
        prefix = f"[calls:{label}]" if label else "[calls]"
        return (
            f"{prefix} "
            f"adzuna={self._adzuna_calls}/{config.MAX_ADZUNA_CALLS_PER_RUN} | "
            f"cheap={self._role_calls.get('cheap', 0)}/{config.MAX_CHEAP_LLM_CALLS_PER_RUN} | "
            f"main={self._role_calls.get('main', 0)}/{config.MAX_MAIN_LLM_CALLS_PER_RUN} | "
            f"fallback={self._role_calls.get('fallback', 0)}/{config.MAX_FALLBACK_LLM_CALLS_PER_RUN}"
        )

    def print_live_counter(self, label: str = "") -> None:
        """Print the current running API call counter cleanly without secret values."""
        with self._lock:
            line = self._format_live_counter_locked(label=label)
        print(line)

    def reset(self) -> None:
        """Clear accumulated counts for a fresh run."""
        with self._lock:
            self._stats.clear()
            self._run_model_map.clear()
            self._run_role_map.clear()
            self._role_calls = {"cheap": 0, "main": 0, "fallback": 0, "unknown": 0}
            self._adzuna_calls = 0
            self._fallback_events.clear()

    def for_role(self, role: str) -> BaseCallbackHandler:
        """Return a proxy callback tagging every chat model call with its Scout tier role."""
        return _RoleCallbackProxy(self, role)

    def print_summary(self) -> None:
        """Print per-model call and token usage with tier role labels to stdout."""
        stats = self.snapshot()
        roles = self.role_summary()
        events = self.fallback_events()
        print("\n=== API & LLM Usage Summary ===")
        print(
            f"- Adzuna API calls: {roles['adzuna']}/{config.MAX_ADZUNA_CALLS_PER_RUN}"
        )
        if not stats:
            print("- LLM calls: none recorded.")
            return
        for model_name, s in sorted(stats.items()):
            print(
                f"- {model_name} [role={s.role}]: calls={s.calls}, "
                f"input_tokens={s.input_tokens}, "
                f"output_tokens={s.output_tokens}, "
                f"total_tokens={s.total_tokens}"
            )
        if events:
            print(f"- Fallback triggers: {len(events)}")
            for ev in events:
                code_str = f"status={ev['status_code']}" if ev["status_code"] is not None else "status=n/a"
                print(
                    f"  * {ev['schema_or_node']}: {ev['reason_code']} "
                    f"({ev['exception_type']}, {code_str})"
                )


class _RoleCallbackProxy(BaseCallbackHandler):
    """Lightweight delegate attaching an explicit tier role to ModelUsageTracker calls."""

    def __init__(self, tracker: ModelUsageTracker, role: str) -> None:
        super().__init__()
        self._tracker = tracker
        self._role = role

    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[Any]],
        *,
        run_id: Any,
        **kwargs: Any,
    ) -> None:
        self._tracker.on_chat_model_start(
            serialized,
            messages,
            run_id=run_id,
            explicit_role=self._role,
            **kwargs,
        )

    def on_llm_end(
        self,
        response: LLMResult,
        *,
        run_id: Any,
        **kwargs: Any,
    ) -> None:
        self._tracker.on_llm_end(
            response,
            run_id=run_id,
            explicit_role=self._role,
            **kwargs,
        )


_DEFAULT_TRACKER = ModelUsageTracker()


def get_usage_tracker() -> ModelUsageTracker:
    """Return the shared default ModelUsageTracker instance."""
    return _DEFAULT_TRACKER


def _build_chat_model(
    model_name: str,
    *,
    provider_name: str,
    temperature: float,
    role: str = "unknown",
    api_key_override: str | None = None,
    callbacks: list[BaseCallbackHandler] | None = None,
) -> BaseChatModel:
    """Instantiate a provider-agnostic LangChain chat model via init_chat_model."""
    active_callbacks = (
        callbacks if callbacks is not None else [_DEFAULT_TRACKER.for_role(role)]
    )
    spec = config.SUPPORTED_PROVIDERS[provider_name]
    init_kwargs: dict[str, Any] = {
        "model": model_name,
        "model_provider": spec.langchain_provider,
        "temperature": temperature,
        "callbacks": active_callbacks,
    }
    if spec.langchain_provider in ("openai", "anthropic", "google_genai"):
        init_kwargs["timeout"] = config.LLM_TIMEOUT_SECONDS
        init_kwargs["max_retries"] = config.LLM_SDK_MAX_RETRIES
    if spec.base_url:
        init_kwargs["base_url"] = spec.base_url
    effective_key = api_key_override or (os.getenv(spec.api_key_env) or "").strip() or None
    if effective_key:
        if spec.langchain_provider == "google_genai":
            if api_key_override:
                init_kwargs["google_api_key"] = api_key_override
        elif spec.base_url or api_key_override:
            init_kwargs["api_key"] = effective_key
    return init_chat_model(**init_kwargs)


def get_llm(
    temperature: float = 0.2,
    callbacks: list[BaseCallbackHandler] | None = None,
) -> BaseChatModel:
    """Return the main LLM (``LLM_MODEL``), reserved for writing the final brief."""
    return _build_chat_model(
        config.LLM_MODEL,
        provider_name=config.LLM_PROVIDER,
        temperature=temperature,
        role="main",
        api_key_override=config.MAIN_LLM_API_KEY,
        callbacks=callbacks,
    )


def get_cheap_llm(
    temperature: float = 0.0,
    callbacks: list[BaseCallbackHandler] | None = None,
) -> BaseChatModel:
    """Return the fast/cheap LLM (``CHEAP_LLM_MODEL``) for guards, extraction, and tools."""
    return _build_chat_model(
        config.CHEAP_LLM_MODEL,
        provider_name=config.CHEAP_LLM_PROVIDER,
        temperature=temperature,
        role="cheap",
        api_key_override=config.CHEAP_LLM_API_KEY,
        callbacks=callbacks,
    )


def get_fallback_llm(
    temperature: float = 0.0,
    callbacks: list[BaseCallbackHandler] | None = None,
) -> BaseChatModel:
    """Return the fallback LLM (``FALLBACK_LLM_MODEL``) for malformed-output recovery."""
    return _build_chat_model(
        config.FALLBACK_LLM_MODEL,
        provider_name=config.FALLBACK_LLM_PROVIDER,
        temperature=temperature,
        role="fallback",
        api_key_override=config.FALLBACK_LLM_API_KEY,
        callbacks=callbacks,
    )
