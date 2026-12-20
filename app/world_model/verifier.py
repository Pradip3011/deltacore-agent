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
    if timeout_sec <= 0:
        raise ValueError("timeout_sec must be positive.")
    result = run_in_sandbox(
        code,
        {"mode": "predict", "state": state, "action": action},
        timeout_sec=timeout_sec,
    )
    if not result.ok:
        raise RuntimeError(result.error or "Sandbox prediction failed.")
    data = result.data if isinstance(result.data, dict) else {}
    predicted = data.get("predicted_state")
    if not isinstance(predicted, dict):
        raise RuntimeError("Sandbox returned invalid predicted_state payload.")
    return dict(predicted)


def verify_model_code(
    code: str,
    transitions: list[dict[str, Any]],
    *,
    timeout_sec: float = 3.0,
) -> VerificationResult:
    """Replay every transition against candidate Python code inside the isolated sandbox."""
    total = len(transitions)
    if timeout_sec <= 0:
        return VerificationResult(
            passed=False,
            passed_count=0,
            total_count=total,
            first_failure_diff="timeout_sec must be positive.",
            timed_out=False,
        )
    result = run_in_sandbox(
        code,
        {"mode": "verify", "transitions": transitions},
        timeout_sec=timeout_sec,
    )
    if not result.ok:
        return VerificationResult(
            passed=False,
            passed_count=0,
            total_count=total,
            first_failure_diff=result.error or "Sandbox verification failed.",
            timed_out=bool(result.timed_out),
        )

    data = result.data if isinstance(result.data, dict) else {}
    reported_total = int(data.get("total_count", total) or total)
    raw_passed = int(data.get("passed_count", 0) or 0)
    clamped_passed = max(0, min(raw_passed, reported_total))
    return VerificationResult(
        passed=bool(data.get("passed", False)),
        passed_count=clamped_passed,
        total_count=reported_total,
        first_failure_diff=str(data.get("first_failure_diff") or ""),
        timed_out=bool(result.timed_out),
    )


def verify_model_file(
    model_path: str | Path,
    transitions: list[dict[str, Any]],
    *,
    timeout_sec: float = 3.0,
) -> VerificationResult:
    """Read a world_model_vN.py file and verify it against all recorded transitions."""
    path = Path(model_path)
    if not path.is_file():
        return VerificationResult(
            passed=False,
            passed_count=0,
            total_count=len(transitions),
            first_failure_diff=f"Model file not found: {path}",
            timed_out=False,
        )
    code = path.read_text(encoding="utf-8")
    return verify_model_code(code, transitions, timeout_sec=timeout_sec)