"""Retry, circuit-breaker and rate-limiting primitives.

Anything that talks to the outside world (data vendor, broker) goes through
these. The clock and sleep function are injectable so tests run instantly and
deterministically instead of actually waiting.
"""

from __future__ import annotations

import functools
import random
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Iterable, TypeVar

from .errors import CircuitOpen
from .logging_utils import get_logger

log = get_logger(__name__)

T = TypeVar("T")

Sleeper = Callable[[float], None]
Clock = Callable[[], float]


@dataclass(frozen=True)
class RetryPolicy:
    """Exponential backoff with full jitter.

    Full jitter (sleep uniformly in ``[0, backoff]``) is used rather than plain
    exponential backoff so that a fleet of workers recovering from the same
    outage does not resynchronise into a thundering herd.
    """

    attempts: int = 4
    base_delay: float = 1.0
    max_delay: float = 30.0
    multiplier: float = 2.0
    jitter: bool = True

    def __post_init__(self) -> None:
        if self.attempts < 1:
            raise ValueError("attempts must be >= 1")
        if self.base_delay < 0 or self.max_delay < 0:
            raise ValueError("delays must be non-negative")

    def delay_for(self, attempt: int, rng: random.Random | None = None) -> float:
        """Delay before retry number ``attempt`` (1-based)."""
        raw = min(self.base_delay * (self.multiplier ** (attempt - 1)), self.max_delay)
        if not self.jitter:
            return raw
        return (rng or random).uniform(0.0, raw)


def retry(
    exceptions: type[BaseException] | tuple[type[BaseException], ...] = Exception,
    policy: RetryPolicy | None = None,
    *,
    sleep: Sleeper = time.sleep,
    rng: random.Random | None = None,
    on_retry: Callable[[int, BaseException, float], None] | None = None,
):
    """Decorator: retry ``exceptions`` according to ``policy``.

    The final attempt's exception propagates unchanged, so callers still see the
    real cause rather than a wrapper.
    """
    policy = policy or RetryPolicy()

    def decorator(fn: Callable[..., T]) -> Callable[..., T]:
        @functools.wraps(fn)
        def wrapper(*args, **kwargs) -> T:
            last: BaseException | None = None
            for attempt in range(1, policy.attempts + 1):
                try:
                    return fn(*args, **kwargs)
                except exceptions as exc:
                    last = exc
                    if attempt == policy.attempts:
                        break
                    delay = policy.delay_for(attempt, rng)
                    log.warning(
                        "retrying after failure",
                        extra={
                            "fn": fn.__qualname__,
                            "attempt": attempt,
                            "of": policy.attempts,
                            "delay_s": round(delay, 3),
                            "error": repr(exc),
                        },
                    )
                    if on_retry is not None:
                        on_retry(attempt, exc, delay)
                    sleep(delay)
            assert last is not None
            raise last

        return wrapper

    return decorator


@dataclass
class CircuitBreaker:
    """Classic three-state breaker: closed -> open -> half-open -> closed.

    After ``failure_threshold`` consecutive failures the circuit opens and calls
    fail fast with :class:`CircuitOpen`. Once ``reset_timeout`` has elapsed a
    single probe call is admitted (half-open); success closes the circuit, and
    failure re-opens it for another full timeout.
    """

    failure_threshold: int = 5
    reset_timeout: float = 60.0
    clock: Clock = time.monotonic
    name: str = "default"

    _failures: int = field(default=0, init=False)
    _opened_at: float | None = field(default=None, init=False)
    _half_open: bool = field(default=False, init=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    @property
    def state(self) -> str:
        """Current state, without admitting a call.

        Reports ``half_open`` as soon as the reset timeout has elapsed, whether
        or not a probe has been attempted yet - otherwise the breaker would
        describe itself as open while it is in fact ready to let a call through.
        """
        with self._lock:
            if self._opened_at is None:
                return "closed"
            if self._half_open or self.clock() - self._opened_at >= self.reset_timeout:
                return "half_open"
            return "open"

    def _admit(self) -> None:
        """Raise if the call must not be attempted."""
        with self._lock:
            if self._opened_at is None:
                return
            if self.clock() - self._opened_at >= self.reset_timeout:
                self._half_open = True
                log.info("circuit half-open", extra={"circuit": self.name})
                return
            raise CircuitOpen(
                f"circuit {self.name!r} is open after {self._failures} failures"
            )

    def record_success(self) -> None:
        with self._lock:
            self._failures = 0
            self._opened_at = None
            self._half_open = False

    def record_failure(self) -> None:
        with self._lock:
            self._failures += 1
            if self._half_open or self._failures >= self.failure_threshold:
                self._opened_at = self.clock()
                self._half_open = False
                log.error(
                    "circuit opened",
                    extra={"circuit": self.name, "failures": self._failures},
                )

    def call(self, fn: Callable[..., T], *args, **kwargs) -> T:
        self._admit()
        try:
            result = fn(*args, **kwargs)
        except Exception:
            self.record_failure()
            raise
        self.record_success()
        return result

    def __call__(self, fn: Callable[..., T]) -> Callable[..., T]:
        @functools.wraps(fn)
        def wrapper(*args, **kwargs) -> T:
            return self.call(fn, *args, **kwargs)

        return wrapper


@dataclass
class RateLimiter:
    """Token bucket. Blocks until a token is available."""

    rate_per_sec: float
    burst: int = 1
    clock: Clock = time.monotonic
    sleep: Sleeper = time.sleep

    _tokens: float = field(default=0.0, init=False)
    _last: float = field(default=0.0, init=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.rate_per_sec <= 0:
            raise ValueError("rate_per_sec must be positive")
        self._tokens = float(self.burst)
        self._last = self.clock()

    def acquire(self, tokens: float = 1.0) -> None:
        while True:
            with self._lock:
                now = self.clock()
                self._tokens = min(
                    float(self.burst), self._tokens + (now - self._last) * self.rate_per_sec
                )
                self._last = now
                if self._tokens >= tokens:
                    self._tokens -= tokens
                    return
                wait = (tokens - self._tokens) / self.rate_per_sec
            self.sleep(wait)


def first_not_none(values: Iterable[T | None]) -> T | None:
    for value in values:
        if value is not None:
            return value
    return None
