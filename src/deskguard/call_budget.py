"""One model-call allowance shared by every agent."""

import threading


class BudgetExhausted(Exception):
    """Raised when no model call is left; its message is the stop reason."""


class CallBudget:
    def __init__(self, limit: int) -> None:
        if limit < 0:
            raise ValueError("limit cannot be negative")
        self._limit = limit
        self._used = 0
        self._lock = threading.Lock()

    def reserve(self) -> None:
        """Take one call before starting it. A reserved call stays counted even if it later fails (retries count too)."""
        with self._lock:
            if self._used >= self._limit:
                raise BudgetExhausted(f"model-call limit of {self._limit} reached")
            self._used += 1

    @property
    def limit(self) -> int:
        return self._limit

    @property
    def used(self) -> int:
        return self._used

    @property
    def remaining(self) -> int:
        return self._limit - self._used

    @property
    def exhausted(self) -> bool:
        return self._used >= self._limit
