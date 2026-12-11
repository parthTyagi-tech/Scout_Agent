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


class ModelUsageTracker(BaseCallbackHandler):
    """Thread-safe callback handler counting LLM calls and tokens per model."""

    def __init__(self) -> None:
        super().__init__()
        self._lock = Lock()
        self._stats: dict[str, ModelUsageStats] = {}
        self._run_model_map: dict[str, str] = {}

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
        with self._lock:
            self._run_model_map[str(run_id)] = str(model_name)

    def on_llm_end(
        self,
        response: LLMResult,
        *,
        run_id: Any,
        **kwargs: Any,
    ) -> None:
        model_name = self._extract_model_name(response, run_id)
        input_tokens, output_tokens, total_tokens = self._extract_tokens(response)

        with self._lock:
            entry = self._stats.setdefault(model_name, ModelUsageStats())
            entry.calls += 1
            entry.input_tokens += input_tokens
            entry.output_tokens += output_tokens
            entry.total_tokens += total_tokens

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
                )
                for name, s in self._stats.items()
            }

    def total_calls(self) -> int:
        """Return total LLM calls across all models in this tracker."""
        with self._lock:
            return sum(s.calls for s in self._stats.values())

    def reset(self) -> None:
        """Clear accumulated counts for a fresh run."""
        with self._lock:
            self._stats.clear()
            self._run_model_map.clear()

    def print_summary(self) -> None:
        """Print per-model call and token usage to stdout for cost visibility."""
        stats = self.snapshot()
        print("\n=== LLM Usage Summary ===")
        if not stats:
            print("No LLM calls recorded.")
            return
        for model_name, s in sorted(stats.items()):
            print(
                f"- {model_name}: calls={s.calls}, "
                f"input_tokens={s.input_tokens}, "
                f"output_tokens={s.output_tokens}, "
                f"total_tokens={s.total_tokens}"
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
    callbacks: list[BaseCallbackHandler] | None = None,
) -> BaseChatModel:
    """Instantiate a provider-agnostic LangChain chat model via init_chat_model."""
    active_callbacks = callbacks if callbacks is not None else [_DEFAULT_TRACKER]
    spec = config.SUPPORTED_PROVIDERS[provider_name]
    init_kwargs: dict[str, Any] = {
        "model": model_name,
        "model_provider": spec.langchain_provider,
        "temperature": temperature,
        "callbacks": active_callbacks,
    }
    if spec.base_url:
        init_kwargs["base_url"] = spec.base_url
        api_key = (os.getenv(spec.api_key_env) or "").strip()
        if api_key:
            init_kwargs["api_key"] = api_key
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
        callbacks=callbacks,
    )
