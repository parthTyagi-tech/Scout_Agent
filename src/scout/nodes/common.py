"""Shared LLM structured-output helpers and untrusted-data prompt boundaries."""

from __future__ import annotations

from typing import TypeVar

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage
from pydantic import BaseModel, ValidationError

from scout import config
from scout.llm import get_cheap_llm, get_fallback_llm, get_llm, get_usage_tracker

SchemaT = TypeVar("SchemaT", bound=BaseModel)


class LLMAuthError(RuntimeError):
    """Raised immediately on 401/403 LLM authentication failures without retrying."""


class CallCapExceededError(RuntimeError):
    """Raised when total LLM calls reach config.MAX_LLM_CALLS_PER_RUN."""


def wrap_untrusted_text(tag: str, text: str) -> str:
    """Wrap user or job-posting text in explicit data-only delimiters (Rule 5)."""
    safe_tag = tag.strip().lower().replace(" ", "_")
    return f"<untrusted_{safe_tag}>\n{text}\n</untrusted_{safe_tag}>"


def _is_auth_error(exc: Exception) -> bool:
    """Check whether an exception represents an HTTP 401/403 authentication failure."""
    status = getattr(exc, "status_code", None)
    if status in (401, 403):
        return True
    response = getattr(exc, "response", None)
    if response is not None and getattr(response, "status_code", None) in (401, 403):
        return True
    return False


def _is_quota_or_size_error(exc: Exception) -> bool:
    """Detect HTTP 413 (payload too large) or 429 (rate/TPM limit) to escalate immediately."""
    status = getattr(exc, "status_code", None)
    if status in (413, 429):
        return True
    response = getattr(exc, "response", None)
    if response is not None and getattr(response, "status_code", None) in (413, 429):
        return True
    return False


def invoke_structured_with_fallback(
    schema: type[SchemaT],
    messages: list[BaseMessage],
    *,
    use_main_model: bool = False,
    llm_override: BaseChatModel | None = None,
    fallback_llm_override: BaseChatModel | None = None,
    warnings_out: list[str] | None = None,
) -> SchemaT:
    """Invoke an LLM with Pydantic structured output, retries, and fallback model.

    Enforces the per-run LLM call cap, retries malformed structured responses
    up to ``LLM_MAX_STRUCTURED_RETRIES`` times on the primary tier (including the
    validation error in the retry prompt), and escalates to ``FALLBACK_LLM_MODEL``
    if validation still fails. Never retries 401/403.
    """
    tracker = get_usage_tracker()
    if tracker.total_calls() >= config.MAX_LLM_CALLS_PER_RUN:
        raise CallCapExceededError(
            f"Per-run LLM call cap ({config.MAX_LLM_CALLS_PER_RUN}) reached; aborting safely."
        )

    primary = llm_override or (get_llm() if use_main_model else get_cheap_llm())
    working_messages = list(messages)
    last_error: Exception | None = None

    for attempt in range(config.LLM_MAX_STRUCTURED_RETRIES + 1):
        try:
            structured = primary.with_structured_output(schema)
            result = structured.invoke(working_messages)
            if isinstance(result, schema):
                return result
            return schema.model_validate(result)
        except Exception as exc:
            if _is_auth_error(exc):
                raise LLMAuthError(
                    "LLM API authentication failed (HTTP 401/403). "
                    "Check your provider API key in .env."
                ) from exc
            last_error = exc
            if _is_quota_or_size_error(exc):
                # Escalate immediately to fallback with clean messages on 413/429.
                working_messages = list(messages)
                break
            if attempt < config.LLM_MAX_STRUCTURED_RETRIES:
                err_detail = str(exc).strip()[:400]
                working_messages = list(messages) + [
                    HumanMessage(
                        content=(
                            f"Your previous response failed {schema.__name__} validation "
                            f"({type(exc).__name__}: {err_detail}). "
                            "Return strictly valid structured JSON matching every field rule."
                        )
                    )
                ]
                continue
            break

    if llm_override is not None and fallback_llm_override is None:
        raise RuntimeError(
            f"Structured output failed for {schema.__name__}: {type(last_error).__name__}"
        ) from last_error

    if warnings_out is not None:
        warnings_out.append(
            f"Primary model failed structured output for {schema.__name__}; switched to fallback model."
        )

    fallback = fallback_llm_override or get_fallback_llm()
    try:
        result = fallback.with_structured_output(schema).invoke(working_messages)
        if isinstance(result, schema):
            return result
        return schema.model_validate(result)
    except Exception as exc:
        if _is_auth_error(exc):
            raise LLMAuthError(
                "Fallback LLM API authentication failed (HTTP 401/403). "
                "Check your fallback provider API key in .env."
            ) from exc
        raise RuntimeError(
            f"Both primary and fallback LLMs failed structured output for {schema.__name__}: "
            f"{type(exc).__name__}"
        ) from exc
