"""P0 tests: Scenario_02 & Scenario_03 (state graph, >=60% compaction, PII scrub, EWM API)."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from app.memory.db import DeltaCoreDB, SQLiteTransitionStore
from app.memory.pii_scrubber import PIIScrubber
from app.memory.rule_revision import RuleRevisor
from app.memory.state_graph import SymbolicStateGraph


def test_pii_scrubber_redacts_secrets_and_ids_without_corrupting_hashes() -> None:
    scrubber = PIIScrubber()
    state_hash = "a1b2c3d4e5f60718293a4b5c6d7e8f90123456789012345678901234567890ab"
    sample = {
        "note": (
            "Contact alice@example.com | PAN ABCDE1234F | Aadhaar 2345 6789 0123 | "
            "SSN 123-45-6789 | AIzaSyDummyKeyValue123456789012345 | "
            "sk-test1234567890abcdef | "
            "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0."
            "dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U"
        ),
        "nested": [{"credential": "password=SuperSecretPassword99"}],
        "hash": state_hash,
    }
    result = scrubber.scrub_value(sample)
    serialized = json.dumps(result.value)

    for leaked in (
        "alice@example.com",
        "ABCDE1234F",
        "2345 6789 0123",
        "123-45-6789",
        "AIzaSyDummyKeyValue123456789012345",
        "sk-test1234567890abcdef",
        "eyJhbGciOiJIUzI1NiJ9",
        "SuperSecretPassword99",
    ):
        assert leaked not in serialized

    assert state_hash in serialized
    assert result.total_redactions >= 8
    assert sample["note"].startswith("Contact alice@example.com")  # input never mutated


def test_sqlite_persists_scrubbed_rules_hypotheses_and_audit_logs(tmp_path: Path) -> None:
    db_path = tmp_path / "persisted.db"
    db_url = f"sqlite:///{db_path}"

    db1 = DeltaCoreDB(db_url)
    graph1 = SymbolicStateGraph(db1)
    rule_id = graph1.record_rule(
        domain="Operations",
        condition_pattern="owner alice@example.com reports high idle spend",
        action_rule="use key AIzaSyDummyKeyValue123456789012345? no, rightsize first",
        confidence=0.9,
        source_session_id="session-1",
    )
    db1.record_hypothesis(
        run_id="run-1",
        domain="Operations",
        summary="Email bob@example.com before shutting down node",
        category="low_cost",
        score=8.8,
    )
    db1.close()

    # Re-open from disk to verify persistence and confirm raw PII never landed in SQLite.
    db2 = DeltaCoreDB(db_url)
    graph2 = SymbolicStateGraph(db2)
    stored = graph2.get_rule(rule_id)
    assert stored is not None
    assert "alice@example.com" not in stored["condition_pattern"]
    assert "AIzaSyDummyKeyValue123456789012345" not in stored["action_rule"]
    assert "[REDACTED_EMAIL]" in stored["condition_pattern"]
    assert "[REDACTED_API_KEY]" in stored["action_rule"]

    raw_bytes = db_path.read_bytes().decode("utf-8", errors="ignore")
    assert "alice@example.com" not in raw_bytes
    assert "bob@example.com" not in raw_bytes
    assert "AIzaSyDummyKeyValue123456789012345" not in raw_bytes
    db2.close()


def test_state_graph_cross_session_transfer_and_compaction_over_60_percent(
    test_db: DeltaCoreDB,
) -> None:
    graph = SymbolicStateGraph(test_db)
    graph.record_rule(
        domain="Operations",
        condition_pattern="unused staging cluster",
        action_rule="schedule nightly stop",
        confidence=0.92,
        source_session_id="session-old",
    )
    graph.record_rule(
        domain="global",
        condition_pattern="unverified vendor quote",
        action_rule="verify pricing before recommending",
        confidence=0.88,
        source_session_id="session-old",
    )

    transferred = graph.get_active_rules("Operations")
    assert len(transferred) == 2
    assert transferred[0]["confidence"] >= transferred[1]["confidence"]

    verbose_history = [
        {
            "turn": idx,
            "user": "Detailed operational incident context and logs. " * 8,
            "assistant": "Comprehensive multi-paragraph analysis and options. " * 8,
        }
        for idx in range(15)
    ]
    compacted = graph.compact_context(verbose_history, domain="Operations")
    assert compacted.reduction_ratio >= 0.60
    assert compacted.compacted_chars < compacted.raw_chars
    assert len(compacted.compacted_payload["rules"]) == 2


def test_advisory_endpoint_receives_transferred_rules_and_feedback_revises_rule(
    client: TestClient,
    test_db: DeltaCoreDB,
) -> None:
    graph = SymbolicStateGraph(test_db)
    rule_id = graph.record_rule(
        domain="Operations",
        condition_pattern="idle compute spike",
        action_rule="rightsize before buying capacity",
        confidence=0.85,
        source_session_id="session-prior",
    )

    adv_resp = client.post(
        "/v1/advisory",
        json={
            "domain": "Operations",
            "objective": "Reduce monthly cloud spend by 30 percent.",
            "budget": 400.0,
            "timeline": "30 days",
        },
    )
    assert adv_resp.status_code == 200
    body = adv_resp.json()
    assert len(body["diagnostics"]["transferred_rules"]) == 1
    assert rule_id in body["diagnostics"]["transferred_rules"][0]

    # Failure 1: active (0.85) -> downgraded (0.60), dropped from active transfer.
    fb1 = client.post(
        "/v1/feedback",
        json={
            "rule_id": rule_id,
            "outcome": "failure",
            "reason": "Caused peak latency for user ops@example.com",
        },
    )
    assert fb1.status_code == 200
    assert fb1.json()["new_status"] == "downgraded"
    assert fb1.json()["new_confidence"] == 0.60
    assert graph.get_active_rules("Operations") == []

    # Failure 2: 0.60 -> 0.35 (still downgraded).
    fb2 = client.post("/v1/feedback", json={"rule_id": rule_id, "outcome": "failure"})
    assert fb2.status_code == 200
    assert fb2.json()["new_confidence"] == 0.35

    # Failure 3: 0.35 -> 0.10 -> pruned.
    fb3 = client.post("/v1/feedback", json={"rule_id": rule_id, "outcome": "failure"})
    assert fb3.status_code == 200
    assert fb3.json()["new_status"] == "pruned"

    # Missing rule -> HTTP 404.
    missing = client.post(
        "/v1/feedback",
        json={"rule_id": "does-not-exist", "outcome": "failure"},
    )
    assert missing.status_code == 404
    assert missing.json()["code"] == "rule_not_found"

    # Audit log scrubbed the email from feedback reason.
    audits = json.dumps(test_db.get_audit_logs(event_type="rule_feedback_applied"))
    assert "ops@example.com" not in audits
    assert "[REDACTED_EMAIL]" in audits


def test_rule_revisor_recovers_downgraded_rule_on_success(test_db: DeltaCoreDB) -> None:
    graph = SymbolicStateGraph(test_db)
    revisor = RuleRevisor(test_db)
    rule_id = graph.record_rule(
        domain="QA",
        condition_pattern="flaky locator timeout",
        action_rule="use role-based web-first assertion",
        confidence=0.80,
    )
    down = revisor.apply_feedback(rule_id, outcome="failure", reason="One selector changed")
    assert down.new_status == "downgraded"
    assert down.new_confidence == 0.55

    up1 = revisor.apply_feedback(rule_id, outcome="success")
    assert up1.new_status == "downgraded"
    up2 = revisor.apply_feedback(rule_id, outcome="success")
    assert up2.new_status == "active"
    assert up2.new_confidence == 0.65


def test_ewm_http_endpoints_persist_transitions_in_sqlite(
    client: TestClient,
    test_db: DeltaCoreDB,
) -> None:
    step1 = client.post("/v1/ewm/step", json={"action": "RIGHT"})
    assert step1.status_code == 200
    assert step1.json()["prediction_matched"] is True
    assert step1.json()["model_version"] == 1
    assert step1.json()["transition_count"] == 1

    step2 = client.post("/v1/ewm/step", json={"action": "RIGHT"})
    assert step2.status_code == 200
    assert step2.json()["prediction_matched"] is False
    assert step2.json()["patched"] is True
    assert step2.json()["model_version"] == 2
    assert step2.json()["transition_count"] == 2

    state = client.get("/v1/ewm/state")
    assert state.status_code == 200
    assert state.json()["transition_count"] == 2
    assert state.json()["model_version"] == 2

    invalid = client.post("/v1/ewm/step", json={"action": "TELEPORT"})
    assert invalid.status_code == 422

    store = SQLiteTransitionStore(test_db, env_id="default")
    assert len(store.get_all_transitions()) == 2