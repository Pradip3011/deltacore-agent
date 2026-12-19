"""P0 tests: Scenario_06 & Scenario_Outline_02 ($0.50 cap, loops, timeout, 429, HITL)."""

from __future__ import annotations

import json
from decimal import Decimal

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.core.approval_gate import ApprovalGate, WriteBlockedError
from app.core.guardrails import (
    BudgetExceededError,
    GuardrailEngine,
    LoopDetectedError,
    SessionExpiredError,
)
from app.main import create_app
from app.memory.db import DeltaCoreDB

VALID_PAYLOAD = {
    "domain": "Engineering",
    "objective": "Verify Step 1 runtime guardrails.",
    "budget": 100.0,
    "timeline": "7 days",
}


def test_run_budget_cap_blocks_overrun_with_exact_decimal_math(
    guardrail_engine: GuardrailEngine,
) -> None:
    for _ in range(5):
        total = guardrail_engine.check_and_record_cost("run-1", 0.10)
    assert total == Decimal("0.50")

    with pytest.raises(BudgetExceededError) as exc_info:
        guardrail_engine.check_and_record_cost("run-1", 0.01)

    assert exc_info.value.code == "run_budget_exceeded"
    assert guardrail_engine.get_run_cost("run-1") == Decimal("0.50")


def test_daily_budget_cap_blocks_excess_runs(fake_clock) -> None:
    engine = GuardrailEngine(
        max_run_cost_usd=Decimal("0.50"),
        daily_cost_cap_usd=Decimal("1.00"),
        clock=fake_clock,
        date_provider=lambda: "2026-12-18",
    )
    engine.check_and_record_cost("run-a", Decimal("0.50"))
    engine.check_and_record_cost("run-b", Decimal("0.50"))

    with pytest.raises(BudgetExceededError) as exc_info:
        engine.check_and_record_cost("run-c", Decimal("0.01"))

    assert exc_info.value.code == "daily_budget_exceeded"
    assert engine.get_daily_cost("2026-12-18") == Decimal("1.00")


def test_loop_detector_halts_identical_state_hash_regardless_of_key_order(
    guardrail_engine: GuardrailEngine,
) -> None:
    first_hash = guardrail_engine.check_and_record_state("run-loop", {"b": 2, "a": 1})

    with pytest.raises(LoopDetectedError) as exc_info:
        guardrail_engine.check_and_record_state("run-loop", {"a": 1, "b": 2})

    assert exc_info.value.code == "loop_detected"
    assert exc_info.value.diagnostics["state_hash"] == first_hash
    assert exc_info.value.diagnostics["reason"] == "identical_state_hash"


def test_session_expires_after_five_minute_idle_timeout(
    guardrail_engine: GuardrailEngine,
    fake_clock,
) -> None:
    guardrail_engine.start_session("sess-1")
    fake_clock.advance(300.0)
    guardrail_engine.verify_session("sess-1")  # exact boundary refreshes activity

    fake_clock.advance(300.1)
    with pytest.raises(SessionExpiredError) as exc_info:
        guardrail_engine.verify_session("sess-1")

    assert exc_info.value.code == "session_expired"
    assert exc_info.value.diagnostics["timeout_seconds"] == 300


def test_rate_limit_middleware_returns_429_with_retry_after(fake_clock) -> None:
    cfg = Settings(
        _env_file=None,
        deltacore_env="test",
        llm_provider="mock",
        rate_limit_per_minute=2,
        database_url="sqlite:///:memory:",
    )
    engine = GuardrailEngine(rate_limit_per_minute=2, clock=fake_clock)
    client = TestClient(create_app(settings=cfg, guardrails=engine))

    assert client.post("/v1/advisory", json=VALID_PAYLOAD).status_code == 200
    assert client.post("/v1/advisory", json=VALID_PAYLOAD).status_code == 200

    limited = client.post("/v1/advisory", json=VALID_PAYLOAD)
    assert limited.status_code == 429
    assert int(limited.headers["Retry-After"]) >= 1
    assert limited.json()["code"] == "rate_limit_exceeded"
    assert client.get("/health").status_code == 200

    fake_clock.advance(60.0)
    assert client.post("/v1/advisory", json=VALID_PAYLOAD).status_code == 200


@pytest.mark.parametrize(
    ("exc_factory", "expected_status", "expected_code"),
    [
        (
            lambda: BudgetExceededError(
                "Cap hit", code="run_budget_exceeded", diagnostics={"cap": 0.5}
            ),
            402,
            "run_budget_exceeded",
        ),
        (
            lambda: LoopDetectedError(
                "Loop hit", code="loop_detected", diagnostics={"hash": "abc"}
            ),
            409,
            "loop_detected",
        ),
        (
            lambda: SessionExpiredError(
                "Expired", code="session_expired", diagnostics={"id": "s1"}
            ),
            401,
            "session_expired",
        ),
        (
            lambda: WriteBlockedError("Blocked", code="write_blocked_advisory_mode"),
            403,
            "write_blocked_advisory_mode",
        ),
    ],
)
def test_guardrail_exception_http_mapping(
    test_settings: Settings,
    exc_factory,
    expected_status: int,
    expected_code: str,
) -> None:
    app = create_app(settings=test_settings)

    @app.get("/v1/test-error")
    async def trigger_error() -> None:
        raise exc_factory()

    test_client = TestClient(app)
    response = test_client.get("/v1/test-error")
    assert response.status_code == expected_status
    assert response.json()["code"] == expected_code


def test_hitl_approval_flow_blocks_replay_and_bad_tokens(
    client: TestClient,
    test_db: DeltaCoreDB,
) -> None:
    proposal = client.post(
        "/v1/actions/propose",
        json={
            "action_type": "delete_resource",
            "description": "Remove unused bucket owned by ops@example.com",
            "target": {"bucket": "old-staging"},
        },
    )
    assert proposal.status_code == 200
    body = proposal.json()
    action_id = body["action_id"]
    token = body["approval_token"]
    assert body["status"] == "pending"

    gate = ApprovalGate(test_db)
    with pytest.raises(WriteBlockedError):
        gate.assert_write_allowed(None)
    with pytest.raises(WriteBlockedError):
        gate.assert_write_allowed(action_id)

    missing = client.post(
        "/v1/approve/missing-id",
        json={"approval_token": token, "decision": "approve", "actor": "pj"},
    )
    assert missing.status_code == 404
    assert missing.json()["code"] == "action_not_found"

    bad_token = client.post(
        f"/v1/approve/{action_id}",
        json={"approval_token": "wrong-token", "decision": "approve", "actor": "pj"},
    )
    assert bad_token.status_code == 401
    assert bad_token.json()["code"] == "invalid_approval_token"

    approved = client.post(
        f"/v1/approve/{action_id}",
        json={"approval_token": token, "decision": "approve", "actor": "pj"},
    )
    assert approved.status_code == 200
    assert approved.json()["status"] == "approved"

    replay = client.post(
        f"/v1/approve/{action_id}",
        json={"approval_token": token, "decision": "approve", "actor": "pj"},
    )
    assert replay.status_code == 409
    assert replay.json()["code"] == "approval_replay"

    # Guarded write executes once, then fails on repeat attempt.
    assert gate.execute_guarded_write(action_id, lambda: "done") == "done"
    with pytest.raises(WriteBlockedError):
        gate.execute_guarded_write(action_id, lambda: "done-again")

    audits = json.dumps(test_db.get_audit_logs())
    assert token not in audits
    assert "ops@example.com" not in audits