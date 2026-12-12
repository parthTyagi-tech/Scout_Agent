"""Shared LLM structured-output helpers and untrusted-data prompt boundaries."""

from __future__ import annotations

import time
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
    """Raised when per-tier or global LLM / API call caps are reached."""


def wrap_untrusted_text(tag: str, text: str) -> str:
    """Wrap user or job-posting text in explicit data-only delimiters (Rule 5)."""
    safe_tag = tag.strip().lower().replace(" ", "_")
    return f"<untrusted_{safe_tag}>\n{text}\n</untrusted_{safe_tag}>"


def extract_http_status_code(exc: BaseException) -> int | None:
    """Extract an integer HTTP status code from an exception, its code/response, or its cause."""
    cur: BaseException | None = exc
    for _ in range(4):
        if cur is None:
            break
        status = getattr(cur, "status_code", None)
        if isinstance(status, int):
            return status
        code = getattr(cur, "code", None)
        if isinstance(code, int):
            return code
        response = getattr(cur, "response", None)
        resp_status = getattr(response, "status_code", None) if response is not None else None
        if isinstance(resp_status, int):
            return resp_status
        cur = getattr(cur, "__cause__", None)
    return None


def classify_exception_reason(exc: BaseException) -> tuple[str, str, int | None]:
    """Classify an LLM/API failure strictly via exception type and HTTP status code (Amendment B5).

    Never scans or parses free-text error message strings.
    Returns ``(reason_code, exception_type_name, status_code)``.
    """
    exc_type = type(exc).__name__
    status = extract_http_status_code(exc)
    if status in (401, 403):
        return "auth_error", exc_type, status
    if status == 400:
        return "invalid_request_or_schema_rejected", exc_type, status
    if status == 413:
        return "payload_too_large", exc_type, status
    if status == 429:
        return "rate_or_tpm_limit", exc_type, status
    if exc_type == "LengthFinishReasonError":
        return "output_token_limit_truncated", exc_type, status
    if status is not None and 500 <= status < 600:
        return "provider_server_error", exc_type, status
    if isinstance(exc, ValidationError):
        return "schema_validation_error", exc_type, status
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return "network_or_timeout", exc_type, status
    return f"other_{exc_type}", exc_type, status


def _is_auth_error(exc: Exception) -> bool:
    """Check whether an exception represents an HTTP 401/403 authentication failure."""
    return extract_http_status_code(exc) in (401, 403)


def _is_quota_or_size_error(exc: Exception) -> bool:
    """Detect HTTP 400/413/429 or LengthFinishReasonError to escalate immediately without retries."""
    if extract_http_status_code(exc) in (400, 413, 429):
        return True
    return type(exc).__name__ == "LengthFinishReasonError"


def enforce_llm_tier_cap(role: str) -> None:
    """Abort clearly when either the global or tier-specific LLM call cap is reached."""
    tracker = get_usage_tracker()
    if tracker.total_calls() >= config.MAX_LLM_CALLS_PER_RUN:
        raise CallCapExceededError(
            f"Per-run LLM call cap ({config.MAX_LLM_CALLS_PER_RUN}) reached; aborting safely."
        )
    tier_caps = {
        "cheap": config.MAX_CHEAP_LLM_CALLS_PER_RUN,
        "main": config.MAX_MAIN_LLM_CALLS_PER_RUN,
        "fallback": config.MAX_FALLBACK_LLM_CALLS_PER_RUN,
    }
    cap = tier_caps.get(role)
    if cap is not None and tracker.calls_for_role(role) >= cap:
        raise CallCapExceededError(
            f"Per-run {role}-tier LLM call cap ({cap}) reached; aborting safely."
        )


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

    Enforces per-tier and global LLM call caps, retries malformed structured responses
    up to ``LLM_MAX_STRUCTURED_RETRIES`` times on the primary tier (including the
    validation error in the retry prompt), and escalates to ``FALLBACK_LLM_MODEL``
    if validation or 413/429 rate/payload errors occur. Never retries 401/403.
    """
    primary_role = "main" if use_main_model else "cheap"
    enforce_llm_tier_cap(primary_role)

    primary = llm_override or (get_llm() if use_main_model else get_cheap_llm())
    working_messages = list(messages)
    last_error: Exception | None = None

    for attempt in range(config.LLM_MAX_STRUCTURED_RETRIES + 1):
        enforce_llm_tier_cap(primary_role)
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

    tracker = get_usage_tracker()
    reason_code, exc_type, status_code = (
        classify_exception_reason(last_error)
        if last_error is not None
        else ("unknown", "UnknownError", None)
    )
    tracker.record_fallback_event(
        schema_or_node=schema.__name__,
        exception_type=exc_type,
        status_code=status_code,
        reason_code=reason_code,
        primary_model=config.LLM_MODEL if use_main_model else config.CHEAP_LLM_MODEL,
        fallback_model=config.FALLBACK_LLM_MODEL,
    )

    if warnings_out is not None:
        status_note = f", HTTP {status_code}" if status_code is not None else ""
        warnings_out.append(
            f"Primary model triggered fallback for {schema.__name__} "
            f"[{reason_code} via {exc_type}{status_note}]."
        )

    fallback = fallback_llm_override or get_fallback_llm()
    max_fb_attempts = (
        1 + config.FALLBACK_TRANSIENT_RETRIES if fallback_llm_override is None else 1
    )
    last_fb_exc: Exception | None = None
    for fb_attempt in range(max_fb_attempts):
        enforce_llm_tier_cap("fallback")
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
            last_fb_exc = exc
            fb_status = extract_http_status_code(exc)
            is_transient = (
                fb_status in (429, 500, 502, 503, 504)
                or isinstance(exc, (TimeoutError, ConnectionError))
            )
            if is_transient and fb_attempt + 1 < max_fb_attempts:
                time.sleep(config.FALLBACK_TRANSIENT_BACKOFF_SECONDS * (fb_attempt + 1))
                continue
            raise RuntimeError(
                f"Both primary and fallback LLMs failed structured output for {schema.__name__}: "
                f"{type(exc).__name__}"
            ) from exc

    raise RuntimeError(
        f"Both primary and fallback LLMs failed structured output for {schema.__name__}: "
        f"{type(last_fb_exc).__name__}"
    ) from last_fb_exc
