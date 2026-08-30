from __future__ import annotations

import random

import pytest

from hedgefund.errors import CircuitOpen
from hedgefund.resilience import CircuitBreaker, RateLimiter, RetryPolicy, retry


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def test_retry_succeeds_after_transient_failures():
    clock = FakeClock()
    calls = {"n": 0}

    @retry(ValueError, RetryPolicy(attempts=4, base_delay=1.0, jitter=False),
           sleep=clock.sleep)
    def flaky() -> str:
        calls["n"] += 1
        if calls["n"] < 3:
            raise ValueError("not yet")
        return "ok"

    assert flaky() == "ok"
    assert calls["n"] == 3
    assert clock.now == pytest.approx(3.0)  # 1s then 2s


def test_retry_reraises_the_final_error():
    clock = FakeClock()
    calls = {"n": 0}

    @retry(ValueError, RetryPolicy(attempts=3, base_delay=0.5, jitter=False),
           sleep=clock.sleep)
    def always_fails() -> None:
        calls["n"] += 1
        raise ValueError("boom")

    with pytest.raises(ValueError, match="boom"):
        always_fails()
    assert calls["n"] == 3


def test_retry_ignores_unlisted_exceptions():
    calls = {"n": 0}

    @retry(ValueError, RetryPolicy(attempts=3), sleep=lambda _: None)
    def wrong_error() -> None:
        calls["n"] += 1
        raise KeyError("different")

    with pytest.raises(KeyError):
        wrong_error()
    assert calls["n"] == 1


def test_backoff_is_exponential_and_capped():
    policy = RetryPolicy(base_delay=1.0, multiplier=2.0, max_delay=5.0, jitter=False)
    assert [policy.delay_for(i) for i in range(1, 6)] == [1.0, 2.0, 4.0, 5.0, 5.0]


def test_jitter_stays_within_the_backoff_window():
    policy = RetryPolicy(base_delay=4.0, multiplier=1.0, jitter=True)
    rng = random.Random(0)
    for _ in range(100):
        assert 0.0 <= policy.delay_for(1, rng) <= 4.0


def test_invalid_policy_is_rejected():
    with pytest.raises(ValueError):
        RetryPolicy(attempts=0)
    with pytest.raises(ValueError):
        RetryPolicy(base_delay=-1.0)


# -- circuit breaker ------------------------------------------------------
def test_circuit_opens_after_the_threshold():
    clock = FakeClock()
    breaker = CircuitBreaker(failure_threshold=3, reset_timeout=30.0, clock=clock)

    def failing() -> None:
        raise RuntimeError("vendor down")

    for _ in range(3):
        with pytest.raises(RuntimeError):
            breaker.call(failing)
    assert breaker.state == "open"

    with pytest.raises(CircuitOpen):
        breaker.call(failing)


def test_circuit_half_opens_then_closes_on_success():
    clock = FakeClock()
    breaker = CircuitBreaker(failure_threshold=2, reset_timeout=30.0, clock=clock)
    for _ in range(2):
        with pytest.raises(RuntimeError):
            breaker.call(lambda: (_ for _ in ()).throw(RuntimeError()))

    clock.now += 31.0
    assert breaker.state == "half_open"
    assert breaker.call(lambda: "recovered") == "recovered"
    assert breaker.state == "closed"


def test_a_failed_probe_reopens_the_circuit():
    clock = FakeClock()
    breaker = CircuitBreaker(failure_threshold=1, reset_timeout=10.0, clock=clock)
    with pytest.raises(RuntimeError):
        breaker.call(lambda: (_ for _ in ()).throw(RuntimeError()))

    clock.now += 11.0
    with pytest.raises(RuntimeError):
        breaker.call(lambda: (_ for _ in ()).throw(RuntimeError()))
    assert breaker.state == "open"

    clock.now += 5.0  # not yet past the fresh timeout
    with pytest.raises(CircuitOpen):
        breaker.call(lambda: "never runs")


def test_a_success_resets_the_failure_count():
    breaker = CircuitBreaker(failure_threshold=3)
    for _ in range(2):
        with pytest.raises(RuntimeError):
            breaker.call(lambda: (_ for _ in ()).throw(RuntimeError()))
    breaker.call(lambda: "fine")
    for _ in range(2):
        with pytest.raises(RuntimeError):
            breaker.call(lambda: (_ for _ in ()).throw(RuntimeError()))
    assert breaker.state == "closed"


def test_circuit_breaker_as_a_decorator():
    breaker = CircuitBreaker(failure_threshold=1)

    @breaker
    def boom() -> None:
        raise RuntimeError()

    with pytest.raises(RuntimeError):
        boom()
    with pytest.raises(CircuitOpen):
        boom()


# -- rate limiter ---------------------------------------------------------
def test_rate_limiter_spaces_calls_out():
    clock = FakeClock()
    limiter = RateLimiter(rate_per_sec=2.0, burst=1, clock=clock, sleep=clock.sleep)
    limiter.acquire()
    start = clock.now
    limiter.acquire()
    assert clock.now - start == pytest.approx(0.5)


def test_burst_is_allowed_immediately():
    clock = FakeClock()
    limiter = RateLimiter(rate_per_sec=1.0, burst=3, clock=clock, sleep=clock.sleep)
    for _ in range(3):
        limiter.acquire()
    assert clock.now == 0.0


def test_rate_must_be_positive():
    with pytest.raises(ValueError):
        RateLimiter(rate_per_sec=0.0)
