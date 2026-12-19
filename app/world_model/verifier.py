"""Deterministic replay verifier against 100% of historical transitions."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.world_model.sandbox import run_in_sandbox


@dataclass(frozen=True)
class VerificationResult:
    """Outcome of replaying every historical ground-truth transition against candidate code."""

    passed: bool
    passed_count: int
    total_count: int
    first_failure_diff: str = ""
    timed_out: bool = False


def predict_with_model(
    code: str,
    state: dict[str, Any],
    action: str,
    *,
    timeout_sec: float = 3.0,
) -> dict[str, Any]:
    """Run one single-step prediction inside the isolated sandbox."""
    result = run_in_sandbox(
        code,
        {"mode": "predict", "state": state, "action": action},
        timeout_sec=timeout_sec,
    )
    if not result.ok:
        raise RuntimeError(result.error)
    return dict(result.data["predicted_state"])


def verify_model_code(
    code: str,
    transitions: list[dict[str, Any]],
    *,
    timeout_sec: float = 3.0,
) -> VerificationResult:
    """Replay every transition against candidate Python code inside the isolated sandbox."""
    result = run_in_sandbox(
        code,
        {"mode": "verify", "transitions": transitions},
        timeout_sec=timeout_sec,
    )
    if not result.ok:
        return VerificationResult(
            passed=False,
            passed_count=0,
            total_count=len(transitions),
            first_failure_diff=result.error,
            timed_out=result.timed_out,
        )

    return VerificationResult(
        passed=bool(result.data["passed"]),
        passed_count=int(result.data["passed_count"]),
        total_count=int(result.data["total_count"]),
        first_failure_diff=str(result.data["first_failure_diff"]),
    )


def verify_model_file(
    model_path: str | Path,
    transitions: list[dict[str, Any]],
    *,
    timeout_sec: float = 3.0,
) -> VerificationResult:
    """Read a world_model_vN.py file and verify it against all recorded transitions."""
    code = Path(model_path).read_text(encoding="utf-8")
    return verify_model_code(code, transitions, timeout_sec=timeout_sec)