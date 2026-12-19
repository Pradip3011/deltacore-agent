"""Spend kill-switch ($0.50 cap), state-hash loop detector, session timeout, and rate limiter."""

from __future__ import annotations

import hashlib
import json
import math
import threading
import time
from collections import deque
from collections.abc import Callable
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any


class GuardrailError(RuntimeError):
    """Base exception for deterministic safety and budget halts."""

    def __init__(
        self,
        message: str,
        *,
        code: str,
        diagnostics: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.diagnostics = diagnostics or {}


class BudgetExceededError(GuardrailError):
    """Raised before an operation would exceed run or daily spend caps."""


class LoopDetectedError(GuardrailError):
    """Raised when an identical candidate or environment state hash repeats."""


class SessionExpiredError(GuardrailError):
    """Raised when a session is missing or idle past the configured timeout."""


def compute_state_hash(state: Any) -> str:
    """Return deterministic SHA-256 hash of a JSON-serializable state object."""
    canonical = json.dumps(state, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _utc_today() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%d")


def _to_decimal(amount: float | str | Decimal) -> Decimal:
    value = amount if isinstance(amount, Decimal) else Decimal(str(amount))
    if not value.is_finite():
        raise ValueError("Cost must be a finite number.")
    if value < Decimal(0):
        raise ValueError("Cost cannot be negative.")
    return value


class GuardrailEngine:
    """Thread-safe in-memory guardrail tracker for Phase 1 runtime enforcement."""

    def __init__(
        self,
        *,
        max_run_cost_usd: Decimal | float = Decimal("0.50"),
        daily_cost_cap_usd: Decimal | float = Decimal("5.00"),
        session_idle_timeout_sec: int = 300,
        rate_limit_per_minute: int = 60,
        clock: Callable[[], float] = time.monotonic,
        date_provider: Callable[[], str] = _utc_today,
    ) -> None:
        self.max_run_cost_usd = _to_decimal(max_run_cost_usd)
        self.daily_cost_cap_usd = _to_decimal(daily_cost_cap_usd)
        self.session_idle_timeout_sec = session_idle_timeout_sec
        self.rate_limit_per_minute = rate_limit_per_minute
        self._clock = clock
        self._date_provider = date_provider

        self._lock = threading.Lock()
        self._run_costs: dict[str, Decimal] = {}
        self._daily_costs: dict[str, Decimal] = {}
        self._seen_hashes: dict[str, set[str]] = {}
        self._sessions: dict[str, float] = {}
        self._rate_windows: dict[str, deque[float]] = {}

    def check_and_record_cost(self, run_id: str, cost_usd: float | str | Decimal) -> Decimal:
        """Atomically block projected overruns before recording spend."""
        delta = _to_decimal(cost_usd)
        day_key = self._date_provider()

        with self._lock:
            current_run = self._run_costs.get(run_id, Decimal(0))
            current_daily = self._daily_costs.get(day_key, Decimal(0))
            projected_run = current_run + delta
            projected_daily = current_daily + delta

            if projected_run > self.max_run_cost_usd:
                raise BudgetExceededError(
                    "Run budget cap exceeded; task aborted before spend.",
                    code="run_budget_exceeded",
                    diagnostics={
                        "run_id": run_id,
                        "current_run_cost_usd": float(current_run),
                        "attempted_cost_usd": float(delta),
                        "max_run_cost_usd": float(self.max_run_cost_usd),
                    },
                )

            if projected_daily > self.daily_cost_cap_usd:
                raise BudgetExceededError(
                    "Daily budget cap exceeded; excess run blocked.",
                    code="daily_budget_exceeded",
                    diagnostics={
                        "date_utc": day_key,
                        "current_daily_cost_usd": float(current_daily),
                        "attempted_cost_usd": float(delta),
                        "daily_cost_cap_usd": float(self.daily_cost_cap_usd),
                    },
                )

            self._run_costs[run_id] = projected_run
            self._daily_costs[day_key] = projected_daily
            return projected_run

    def get_run_cost(self, run_id: str) -> Decimal:
        with self._lock:
            return self._run_costs.get(run_id, Decimal(0))

    def get_daily_cost(self, day_utc: str | None = None) -> Decimal:
        key = day_utc or self._date_provider()
        with self._lock:
            return self._daily_costs.get(key, Decimal(0))

    def check_and_record_state(self, run_id: str, state: Any) -> str:
        """Hash state and halt immediately if the exact hash was seen in a prior cycle."""
        digest = compute_state_hash(state)
        with self._lock:
            seen = self._seen_hashes.setdefault(run_id, set())
            if digest in seen:
                raise LoopDetectedError(
                    "Identical state hash detected across cycles; loop halted.",
                    code="loop_detected",
                    diagnostics={
                        "run_id": run_id,
                        "state_hash": digest,
                        "unique_states_seen": len(seen),
                        "reason": "identical_state_hash",
                    },
                )
            seen.add(digest)
            return digest

    def start_session(self, session_id: str) -> None:
        """Register or reset a session timestamp."""
        with self._lock:
            self._sessions[session_id] = self._clock()

    def verify_session(self, session_id: str) -> None:
        """Verify session exists and has not exceeded the idle timeout."""
        now = self._clock()
        with self._lock:
            last_seen = self._sessions.get(session_id)
            if last_seen is None:
                raise SessionExpiredError(
                    "Session not found or expired.",
                    code="session_expired",
                    diagnostics={"session_id": session_id},
                )
            idle = now - last_seen
            if idle > self.session_idle_timeout_sec:
                del self._sessions[session_id]
                raise SessionExpiredError(
                    "Session expired due to inactivity.",
                    code="session_expired",
                    diagnostics={
                        "session_id": session_id,
                        "idle_seconds": round(idle, 2),
                        "timeout_seconds": self.session_idle_timeout_sec,
                    },
                )
            self._sessions[session_id] = now

    def check_rate_limit(self, client_id: str) -> tuple[bool, int]:
        """Sliding 60-second window check returning (allowed, retry_after_sec)."""
        now = self._clock()
        cutoff = now - 60.0
        with self._lock:
            window = self._rate_windows.setdefault(client_id, deque())
            while window and window[0] <= cutoff:
                window.popleft()
            if len(window) >= self.rate_limit_per_minute:
                retry_after = max(1, math.ceil(60.0 - (now - window[0])))
                return False, retry_after
            window.append(now)
            return True, 0