"""Pytest configuration providing test-only fallback env vars for offline unit tests."""

from __future__ import annotations

import os

# Test-only mock defaults so importing scout.config during offline unit tests
# does not require live API credentials in .env. Real runs never use these.
_TEST_ENV_DEFAULTS: dict[str, str] = {
    "ADZUNA_APP_ID": "test_mock_adzuna_id",
    "ADZUNA_APP_KEY": "test_mock_adzuna_key",
    "LLM_PROVIDER": "google_genai",
    "LLM_MODEL": "gemini-2.5-pro",
    "CHEAP_LLM_MODEL": "gemini-2.5-flash",
    "FALLBACK_LLM_MODEL": "gemini-2.5-flash",
    "GOOGLE_API_KEY": "test_mock_google_key",
}

for _key, _value in _TEST_ENV_DEFAULTS.items():
    os.environ.setdefault(_key, _value)
