"""Build the real data-provider clients from the configuration and environment variables."""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping
from typing import Any

from .config import Config
from .http import HttpClient, RateLimiter, TimeBudget
from .llm import LLMClient, settings_from_env
from .openaq import OpenAQ
from .openmeteo import OpenMeteo

log = logging.getLogger(__name__)

OPENAQ_KEY_VARIABLE = "OPENAQ_API_KEY"


def make_openaq(
    cfg: Config,
    *,
    max_requests: int | None = None,
    budget: TimeBudget | None = None,
    env: Mapping[str, str] | None = None,
    session: Any = None,
) -> OpenAQ:
    env = os.environ if env is None else env
    key = (env.get(OPENAQ_KEY_VARIABLE) or "").strip()
    if not key:
        log.error("%s is not set; OpenAQ will refuse every request", OPENAQ_KEY_VARIABLE)
    http = HttpClient(
        name="openaq",
        headers={"X-API-Key": key} if key else {},
        limiter=RateLimiter(cfg.openaq.requests_per_minute, cfg.openaq.requests_per_hour),
        max_requests=max_requests,
        budget=budget,
        session=session,
    )
    return OpenAQ(http, cfg.openaq.base_url, monitor_only=cfg.openaq.monitor_only)


def make_meteo(cfg: Config, *, budget: TimeBudget | None = None, session: Any = None) -> OpenMeteo:
    # Open-Meteo's free tier allows 600 requests a minute; this project needs a few a day. The
    # archive of past forecasts is slow for very long windows (see config.yaml), hence 60 s.
    http = HttpClient(
        name="open-meteo",
        limiter=RateLimiter(60, 1500),
        session=session,
        timeout=60.0,
        budget=budget,
    )
    return OpenMeteo(http, cfg.weather)


def make_llm(env: Mapping[str, str] | None = None) -> LLMClient | None:
    """The advisory language model, or None when no ``LLM_API_KEY`` is set."""
    settings = settings_from_env(env)
    if settings is None:
        return None
    log.info("advisories: using %s at %s", settings.model, settings.base_url)
    return LLMClient(settings)
