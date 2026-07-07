"""Loop limit tracking and circuit breaker.

Tracks elapsed runtime, iterations, token/cost budgets, and consecutive
failures against the configured :class:`LoopLimits`. A value of ``0`` means the
corresponding budget is unlimited.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

from loop_agent.core.config import LoopLimits


@dataclass(slots=True)
class LimitTracker:
    """Mutable tracker that reports when a configured limit is exceeded."""

    limits: LoopLimits
    time_source: Callable[[], float] = time.monotonic
    started_at: float = field(default=0.0)
    iterations: int = 0
    tokens: int = 0
    cost: float = 0.0
    consecutive_failures: int = 0

    def __post_init__(self) -> None:
        if self.started_at == 0.0:
            self.started_at = self.time_source()

    def elapsed_minutes(self) -> float:
        return (self.time_source() - self.started_at) / 60.0

    def exceeded_reason(self) -> str | None:
        """Return a human-readable reason if any limit is exceeded, else None."""
        limits = self.limits
        if limits.max_runtime_minutes > 0 and self.elapsed_minutes() >= limits.max_runtime_minutes:
            return f"max runtime reached ({limits.max_runtime_minutes} min)"
        if limits.max_iterations > 0 and self.iterations >= limits.max_iterations:
            return f"max iterations reached ({limits.max_iterations})"
        if limits.max_tokens > 0 and self.tokens >= limits.max_tokens:
            return f"max tokens reached ({limits.max_tokens})"
        if limits.max_cost > 0 and self.cost >= limits.max_cost:
            return f"max cost reached ({limits.max_cost})"
        if (
            limits.max_consecutive_failures > 0
            and self.consecutive_failures >= limits.max_consecutive_failures
        ):
            return (
                f"circuit breaker: {self.consecutive_failures} consecutive failures "
                f"(limit {limits.max_consecutive_failures})"
            )
        return None

    def record_iteration(self) -> None:
        self.iterations += 1

    def record_failure(self) -> None:
        self.consecutive_failures += 1

    def record_success(self) -> None:
        self.consecutive_failures = 0

    def add_usage(self, *, tokens: int = 0, cost: float = 0.0) -> None:
        self.tokens += tokens
        self.cost += cost
