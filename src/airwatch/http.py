"""A small HTTP client for the data APIs: rate limiting, retries and a request budget.

The clock, the sleeping and the network connection can all be replaced, so the tests never wait
and never touch the internet.
"""

from __future__ import annotations

import logging
import time
from collections import deque
from collections.abc import Callable, Mapping
from typing import Any

import requests

log = logging.getLogger(__name__)

USER_AGENT = "india-air-watch/0.1 (research project; github.com/Anny-chan/India-air-watch)"


class ApiError(RuntimeError):
    """The provider answered, but not with data we can use."""


class AuthError(ApiError):
    """The API key is missing, wrong or not allowed to do this."""


class NotFoundError(ApiError):
    """The thing asked for does not exist (any more)."""


class BudgetExhausted(ApiError):
    """The request budget or the provider's rate limit is used up.

    Callers stop politely: what was downloaded so far is kept and the next run carries on.
    """


class RateLimiter:
    """Keeps requests under a per-minute and a per-hour limit by sleeping when needed.

    If staying under the hourly limit would take longer than ``max_wait`` seconds, it raises
    :class:`BudgetExhausted` instead of sleeping, so a CI job never idles for an hour.
    """

    def __init__(
        self,
        per_minute: int,
        per_hour: int,
        *,
        max_wait: float = 900.0,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.per_minute = per_minute
        self.per_hour = per_hour
        self.max_wait = max_wait
        self._clock = clock
        self._sleep = sleep
        self._stamps: deque[float] = deque()

    def wait_turn(self) -> None:
        while True:
            now = self._clock()
            while self._stamps and now - self._stamps[0] >= 3600:
                self._stamps.popleft()
            wait = 0.0
            if len(self._stamps) >= self.per_hour:
                wait = 3600 - (now - self._stamps[0])
            last_minute = [t for t in self._stamps if now - t < 60]
            if len(last_minute) >= self.per_minute:
                wait = max(wait, 60 - (now - last_minute[0]))
            if wait <= 0:
                self._stamps.append(now)
                return
            if wait > self.max_wait:
                raise BudgetExhausted(
                    f"rate limit reached; the next free slot is {wait:.0f} s away"
                )
            self._sleep(wait + 0.01)


class TimeBudget:
    """A wall-clock allowance for a whole run, shared by every client that is given it.

    Once it is used up, the next request raises :class:`BudgetExhausted`, so a long download
    stops between two requests, keeps what it has and leaves the rest for the next run.
    """

    def __init__(self, seconds: float, *, clock: Callable[[], float] = time.monotonic) -> None:
        self.seconds = seconds
        self._clock = clock
        self._ends = clock() + seconds

    def left(self) -> float:
        return self._ends - self._clock()

    def check(self, who: str) -> None:
        if self.left() <= 0:
            raise BudgetExhausted(
                f"{who}: the time allowance of {self.seconds / 60:.0f} minutes is used up"
            )


def _seconds_until_reset(headers: Mapping[str, str]) -> float | None:
    for name in ("x-ratelimit-reset", "retry-after"):
        value = headers.get(name)
        if value is not None:
            try:
                return max(0.0, float(value))
            except ValueError:
                return None
    return None


class HttpClient:
    """GET requests that return parsed JSON."""

    def __init__(
        self,
        *,
        name: str = "api",
        headers: Mapping[str, str] | None = None,
        limiter: RateLimiter | None = None,
        session: Any = None,
        timeout: float = 30.0,
        retries: int = 4,
        backoff: float = 1.0,
        max_requests: int | None = None,
        budget: TimeBudget | None = None,
        max_rate_wait: float = 90.0,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.name = name
        self.headers = {"User-Agent": USER_AGENT, "Accept": "application/json", **(headers or {})}
        self.limiter = limiter
        self.session = session if session is not None else requests.Session()
        self.timeout = timeout
        self.retries = retries
        self.backoff = backoff
        self.max_requests = max_requests
        self.budget = budget
        self.max_rate_wait = max_rate_wait
        self._sleep = sleep
        self.requests_made = 0

    def get_json(self, url: str, params: Mapping[str, Any] | None = None) -> Any:
        return self._request("get", url, params, None)

    def post_json(self, url: str, body: Mapping[str, Any]) -> Any:
        return self._request("post", url, None, body)

    def _request(
        self,
        method: str,
        url: str,
        params: Mapping[str, Any] | None,
        body: Mapping[str, Any] | None,
    ) -> Any:
        failures = 0
        rate_limit_waits = 0
        while True:
            if self.max_requests is not None and self.requests_made >= self.max_requests:
                raise BudgetExhausted(f"{self.name}: request budget of {self.max_requests} used up")
            if self.budget is not None:
                self.budget.check(self.name)
            if self.limiter is not None:
                self.limiter.wait_turn()
            self.requests_made += 1
            try:
                if method == "get":
                    response = self.session.get(
                        url, params=params, headers=self.headers, timeout=self.timeout
                    )
                else:
                    response = self.session.post(
                        url, json=body, headers=self.headers, timeout=self.timeout
                    )
            except (requests.ConnectionError, requests.Timeout) as error:
                failures += 1
                if failures > self.retries:
                    raise ApiError(
                        f"{self.name}: network error after {failures} tries: {error}"
                    ) from error
                self._pause(failures, f"network error ({type(error).__name__})")
                continue

            status = response.status_code
            if status == 200:
                try:
                    return response.json()
                except ValueError as error:
                    raise ApiError(f"{self.name}: answer from {url} is not JSON") from error
            if status == 429:
                wait = _seconds_until_reset(response.headers)
                rate_limit_waits += 1
                if wait is None:
                    wait = 60.0
                if wait > self.max_rate_wait or rate_limit_waits > 3:
                    raise BudgetExhausted(
                        f"{self.name}: rate limited, limit resets in {wait:.0f} s"
                    )
                log.warning("%s: rate limited, waiting %.0f s", self.name, wait + 1)
                self._sleep(wait + 1)
                continue
            body = _snippet(response)
            if status in (401, 403):
                raise AuthError(f"{self.name}: HTTP {status}, the API key was refused: {body}")
            if status == 404:
                raise NotFoundError(f"{self.name}: HTTP 404 for {url}: {body}")
            if status >= 500 or status == 408:
                failures += 1
                if failures > self.retries:
                    raise ApiError(f"{self.name}: HTTP {status} after {failures} tries: {body}")
                self._pause(failures, f"HTTP {status}")
                continue
            raise ApiError(f"{self.name}: HTTP {status} for {url}: {body}")

    def _pause(self, failures: int, why: str) -> None:
        wait = self.backoff * 2 ** (failures - 1)
        log.warning("%s: %s, retrying in %.0f s (try %d)", self.name, why, wait, failures)
        self._sleep(wait)


def _snippet(response: Any, limit: int = 300) -> str:
    try:
        return str(response.text)[:limit].replace("\n", " ")
    except Exception:  # only used to build an error message; never let that fail
        return ""
