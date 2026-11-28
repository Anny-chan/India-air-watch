import pytest
import requests

from airwatch.http import (
    ApiError,
    AuthError,
    BudgetExhausted,
    HttpClient,
    NotFoundError,
    RateLimiter,
    TimeBudget,
)
from tests.helpers import FakeClock, FakeResponse, FakeSession

URL = "https://example.test/v1/thing"


def client(replies, **kwargs):
    clock = FakeClock()
    session = FakeSession(replies)
    http = HttpClient(
        name="test",
        session=session,
        headers={"X-API-Key": "secret-key"},
        sleep=clock.sleep,
        **kwargs,
    )
    return http, session, clock


# -- the rate limiter ---------------------------------------------------------------------------


def test_the_limiter_lets_requests_through_until_the_minute_is_full_and_then_waits():
    clock = FakeClock()
    limiter = RateLimiter(per_minute=3, per_hour=100, clock=clock, sleep=clock.sleep)
    for _ in range(3):
        limiter.wait_turn()
    assert clock.sleeps == []
    limiter.wait_turn()  # the fourth request must wait for the first to leave the window
    assert len(clock.sleeps) == 1
    assert 59.9 <= clock.sleeps[0] <= 60.1


def test_the_limiter_never_lets_more_than_the_limit_into_any_minute():
    clock = FakeClock()
    limiter = RateLimiter(per_minute=5, per_hour=1000, clock=clock, sleep=clock.sleep)
    stamps = []
    for _ in range(40):
        limiter.wait_turn()
        stamps.append(clock.now)
    for i, stamp in enumerate(stamps):
        assert sum(1 for other in stamps[: i + 1] if stamp - other < 60) <= 5


def test_a_wait_longer_than_the_allowance_stops_instead_of_sleeping():
    clock = FakeClock()
    limiter = RateLimiter(per_minute=1000, per_hour=2, max_wait=120, clock=clock, sleep=clock.sleep)
    limiter.wait_turn()
    limiter.wait_turn()
    with pytest.raises(BudgetExhausted, match="rate limit"):
        limiter.wait_turn()
    assert clock.sleeps == []


# -- the client ---------------------------------------------------------------------------------


def test_a_good_answer_is_returned_and_the_key_is_sent():
    http, session, _ = client([FakeResponse(200, {"results": [1]})])
    assert http.get_json(URL, {"a": 1}) == {"results": [1]}
    assert session.calls[0]["headers"]["X-API-Key"] == "secret-key"
    assert session.calls[0]["params"] == {"a": 1}
    assert http.requests_made == 1


def test_server_errors_are_retried_with_growing_pauses():
    http, session, clock = client(
        [
            FakeResponse(503, text="busy"),
            FakeResponse(502, text="busy"),
            FakeResponse(200, {"ok": True}),
        ]
    )
    assert http.get_json(URL) == {"ok": True}
    assert clock.sleeps == [1.0, 2.0]
    assert len(session.calls) == 3


def test_it_gives_up_after_the_retries_and_says_what_happened():
    http, _, _ = client([FakeResponse(500, text="boom")] * 10, retries=2)
    with pytest.raises(ApiError, match="HTTP 500 after 3 tries"):
        http.get_json(URL)


def test_network_errors_are_retried():
    http, _, clock = client(
        [requests.ConnectionError("down"), requests.Timeout("slow"), FakeResponse(200, {"ok": 1})]
    )
    assert http.get_json(URL) == {"ok": 1}
    assert len(clock.sleeps) == 2


def test_a_short_rate_limit_is_waited_out_using_the_providers_reset_header():
    http, _, clock = client(
        [
            FakeResponse(429, headers={"x-ratelimit-reset": "12"}, text="slow down"),
            FakeResponse(200, {"ok": 1}),
        ]
    )
    assert http.get_json(URL) == {"ok": 1}
    assert clock.sleeps == [13.0]


def test_a_long_rate_limit_stops_the_run_instead_of_waiting():
    http, _, clock = client(
        [FakeResponse(429, headers={"x-ratelimit-reset": "3000"}, text="hourly limit")]
    )
    with pytest.raises(BudgetExhausted, match="resets in 3000"):
        http.get_json(URL)
    assert clock.sleeps == []


def test_repeated_rate_limits_stop_the_run():
    replies = [FakeResponse(429, headers={"x-ratelimit-reset": "1"}, text="x")] * 10
    http, _, _ = client(replies)
    with pytest.raises(BudgetExhausted):
        http.get_json(URL)


@pytest.mark.parametrize(
    ("status", "error"),
    [(401, AuthError), (403, AuthError), (404, NotFoundError), (422, ApiError), (400, ApiError)],
)
def test_client_errors_are_not_retried(status, error):
    http, session, _ = client([FakeResponse(status, text="nope")] * 3)
    with pytest.raises(error):
        http.get_json(URL)
    assert len(session.calls) == 1


def test_error_messages_never_contain_the_api_key():
    http, _, _ = client([FakeResponse(401, text="invalid key")])
    with pytest.raises(AuthError) as caught:
        http.get_json(URL)
    assert "secret-key" not in str(caught.value)


def test_an_answer_that_is_not_json_is_an_error():
    http, _, _ = client([FakeResponse(200, payload=None, text="<html>")])
    with pytest.raises(ApiError, match="not JSON"):
        http.get_json(URL)


def test_the_request_budget_is_enforced_before_sending():
    http, session, _ = client([FakeResponse(200, {"n": i}) for i in range(5)], max_requests=2)
    http.get_json(URL)
    http.get_json(URL)
    with pytest.raises(BudgetExhausted, match="budget of 2"):
        http.get_json(URL)
    assert len(session.calls) == 2


def test_retries_count_against_the_budget():
    http, session, _ = client(
        [FakeResponse(500, text="x"), FakeResponse(200, {"ok": 1})], max_requests=2
    )
    http.get_json(URL)
    assert http.requests_made == 2
    assert len(session.calls) == 2


# -- the time allowance -------------------------------------------------------------------------


def test_a_request_after_the_time_allowance_is_refused_without_touching_the_network():
    clock = FakeClock()
    budget = TimeBudget(600, clock=clock)  # ten minutes
    http, session, _ = client(
        [FakeResponse(200, {"ok": 1}), FakeResponse(200, {"ok": 2})], budget=budget
    )
    assert http.get_json(URL) == {"ok": 1}
    clock.now += 599
    assert http.get_json(URL) == {"ok": 2}  # one second left: still allowed
    clock.now += 2
    with pytest.raises(BudgetExhausted, match="time allowance of 10 minutes"):
        http.get_json(URL)
    assert len(session.calls) == 2


def test_two_clients_share_one_allowance():
    clock = FakeClock()
    budget = TimeBudget(60, clock=clock)
    first, _, _ = client([FakeResponse(200, {})], budget=budget)
    second, session, _ = client([FakeResponse(200, {})], budget=budget)
    first.get_json(URL)
    clock.now += 61
    with pytest.raises(BudgetExhausted):
        second.get_json(URL)
    assert session.calls == []
