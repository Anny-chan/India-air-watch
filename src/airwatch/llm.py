"""A minimal client for any OpenAI-compatible chat API (Groq, Google Gemini, OpenAI, ...).

Only used to *word* the advisory. It is optional: with no key the project writes the advisory from
fixed templates. Settings come from environment variables:

* ``LLM_API_KEY``  the key (without it no model is used);
* ``LLM_BASE_URL`` default ``https://api.groq.com/openai/v1`` (free plan);
  for Google Gemini use ``https://generativelanguage.googleapis.com/v1beta/openai``;
* ``LLM_MODEL``    default ``openai/gpt-oss-120b`` (a Groq model name; use e.g.
  ``gemini-3.1-flash-lite`` for Gemini);
* ``LLM_REASONING_EFFORT`` optional ("low", "medium", "high"), for reasoning models only.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass

from .http import ApiError, HttpClient, RateLimiter

DEFAULT_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_MODEL = "openai/gpt-oss-120b"


@dataclass(frozen=True)
class LLMSettings:
    api_key: str
    base_url: str = DEFAULT_BASE_URL
    model: str = DEFAULT_MODEL
    reasoning_effort: str | None = None


def settings_from_env(env: Mapping[str, str] | None = None) -> LLMSettings | None:
    """The model settings, or None when no key is set. Blank values count as unset."""
    env = os.environ if env is None else env

    def get(name: str) -> str:
        return (env.get(name) or "").strip()

    key = get("LLM_API_KEY")
    if not key:
        return None
    return LLMSettings(
        api_key=key,
        base_url=get("LLM_BASE_URL") or DEFAULT_BASE_URL,
        model=get("LLM_MODEL") or DEFAULT_MODEL,
        reasoning_effort=get("LLM_REASONING_EFFORT").lower() or None,
    )


class LLMClient:
    def __init__(self, settings: LLMSettings, http: HttpClient | None = None) -> None:
        self.settings = settings
        self.http = http or HttpClient(
            name="llm",
            headers={
                "Authorization": f"Bearer {settings.api_key}",
                "Content-Type": "application/json",
            },
            limiter=RateLimiter(per_minute=15, per_hour=500),
            timeout=60.0,
            retries=2,
        )

    @property
    def model(self) -> str:
        return self.settings.model

    def complete(self, system: str, user: str, max_tokens: int = 600) -> str:
        body: dict = {
            "model": self.settings.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": 0.2,
            "max_tokens": max_tokens,
        }
        if self.settings.reasoning_effort:
            body["reasoning_effort"] = self.settings.reasoning_effort
        url = self.settings.base_url.rstrip("/") + "/chat/completions"
        payload = self.http.post_json(url, body)
        try:
            text = payload["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as error:
            raise ApiError("llm: the answer has no message text") from error
        if not isinstance(text, str) or not text.strip():
            raise ApiError("llm: the answer is empty")
        return clean_completion(text)


_THINK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def clean_completion(text: str) -> str:
    """Remove reasoning tags and the quotes some models put around their answer."""
    text = _THINK.sub("", text).strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'“”":
        text = text[1:-1].strip()
    return text
