"""Exception hierarchy.

Every failure mode the bot can hit gets a named type so callers can decide
what is retryable, what should halt trading, and what is a programming bug.
"""

from __future__ import annotations


class HedgeFundError(Exception):
    """Base class for every error raised by this package."""


class ConfigError(HedgeFundError):
    """Configuration is missing, malformed, or internally inconsistent."""


class DataError(HedgeFundError):
    """Base class for data-layer failures."""


class DataValidationError(DataError):
    """Market data violated a schema or sanity invariant."""


class DataUnavailableError(DataError):
    """Data source could not supply the requested range (often transient)."""


class ModelError(HedgeFundError):
    """Model could not be fitted, or was used before being fitted."""


class LeakageError(HedgeFundError):
    """A look-ahead / information-leakage invariant was violated.

    This is deliberately fatal: a leaking backtest is worse than no backtest,
    because it produces confident, wrong numbers.
    """


class ExecutionError(HedgeFundError):
    """Base class for broker / order failures."""


class OrderRejected(ExecutionError):
    """Broker refused the order. Not retryable without changing the order."""


class InsufficientFunds(ExecutionError):
    """Order would breach available buying power."""


class BrokerUnavailable(ExecutionError):
    """Broker connection failed. Usually retryable."""


class RiskLimitBreached(HedgeFundError):
    """A hard risk limit was hit. Trading must stop until a human clears it."""


class CircuitOpen(HedgeFundError):
    """A circuit breaker is open; the call was not attempted."""
