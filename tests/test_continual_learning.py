"""Tests for continual-learning retention gates, consolidation, and rollback."""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from app.memory.consolidator import TraceConsolidator
from app.memory.contradiction_hook import PostToolContradictionHook
from app.memory.db import DeltaCoreDB, SQLiteTransitionStore, compute_regime_signature
from app.memory.rule_revision import RuleRevisor
from app.memory.state_graph import SymbolicStateGraph


def test_retention_gate_promote_quarantine_and_rollback() -> None:
    db = DeltaCoreDB("sqlite:///:memory:")
    try:
        revisor = RuleRevisor(db)
        reg_a = compute_regime_signature(["constraint_a"])
        reg_b = compute_regime_signature(["constraint_b"])
        reg_c = compute_regime_signature(["constraint_c"])
        chain = [reg_a, reg_b, reg_c]

        db.upsert_regime_rule(
            rule_id="rule_pass_c",
            domain="continual",
            condition_pattern="cond",
            action_rule="act",
            regime_signature=reg_a,
            confidence=0.8,
            status="downgraded",
        )
        promoted = revisor.promote_with_retention_gate(
            "rule_pass_c",
            regime_chain=chain,
            anchor_regime_signature=reg_a,
            target_regime_signature=reg_c,
            retention_score=0.94,
            ood_pass_rate_delta=0.01,
            transfer_delta=0.12,
            run_id="run-pass",
        )
        assert promoted.promoted is True
        assert promoted.new_status == "active"

        db.upsert_regime_rule(
            rule_id="rule_fail_c",
            domain="continual",
            condition_pattern="cond",
            action_rule="act",
            regime_signature=reg_b,
            confidence=0.9,
            status="active",
        )
        blocked = revisor.promote_with_retention_gate(
            "rule_fail_c",
            regime_chain=chain,
            anchor_regime_signature=reg_a,
            target_regime_signature=reg_c,
            retention_score=0.70,
            ood_pass_rate_delta=-0.20,
            run_id="run-fail",
        )
        assert blocked.promoted is False
        assert blocked.new_status == "quarantined"
        assert db.rollback_rule("rule_fail_c", run_id="run-rollback") is True

        runs = db.list_consolidation_runs("continual")
        assert len(runs) == 2
        assert {r["promoted"] for r in runs} == {False, True}
    finally:
        db.close()


def test_regime_isolation_and_replay_rejection() -> None:
    db = DeltaCoreDB("sqlite:///:memory:")
    try:
        graph = SymbolicStateGraph(db)
        reg_a = compute_regime_signature(["regime_a"])
        reg_b = compute_regime_signature(["regime_b"])

        graph.record_rule(
            domain="ops",
            condition_pattern="high_cpu",
            action_rule="scale_a",
            regime_signature=reg_a,
            rule_id="rule_a",
        )
        graph.record_rule(
            domain="ops",
            condition_pattern="baseline",
            action_rule="noop",
            regime_signature="global",
            rule_id="rule_global",
        )

        rules_b = graph.get_active_rules("ops", regime_signature=reg_b, include_global=True)
        ids_b = {r["rule_id"] for r in rules_b}
        assert "rule_a" not in ids_b
        assert "rule_global" in ids_b

        store = SQLiteTransitionStore(db, env_id="env-replay-fail")
        store.log_transition({"technical_limits": ["regime_b"]}, "scale_b", {"failed": False})
        store.log_transition({"technical_limits": ["regime_b"]}, "scale_b", {"failed": True})
        store.log_transition({"technical_limits": ["regime_b"]}, "scale_b", {"failed": False})

        db.upsert_regime_rule(
            rule_id="cand_b",
            domain="ops",
            condition_pattern="high_cpu",
            action_rule="scale_b",
            regime_signature=reg_b,
            status="candidate",
        )
        replay = graph.replay_and_promote_candidate(
            "cand_b",
            env_id="env-replay-fail",
            min_support=3,
            min_pass_rate=1.0,
        )
        assert replay.promoted is False
        assert replay.new_status == "candidate"
    finally:
        db.close()


def test_consolidator_quarantines_conflicting_bucket() -> None:
    db = DeltaCoreDB("sqlite:///:memory:")
    try:
        store = SQLiteTransitionStore(db, env_id="env-conflict")
        state = {"technical_limits": ["strict_sla"]}
        for _ in range(2):
            store.log_transition(state, "retry_now", {"failed": False})
        store.log_transition(state, "retry_now", {"failed": True})

        consolidator = TraceConsolidator(db, min_support=3)
        res = consolidator.consolidate_env(env_id="env-conflict", domain="ops")
        assert res.promoted_rule_ids == []
        assert len(res.quarantined_rule_ids) == 1
    finally:
        db.close()


def test_contradiction_hook_and_replay_gate() -> None:
    db = DeltaCoreDB("sqlite:///:memory:")
    try:
        graph = SymbolicStateGraph(db)
        reg = compute_regime_signature(["tier_1"])
        hook = PostToolContradictionHook(db, graph=graph)

        rule_id = "rule_hook_target"
        db.upsert_regime_rule(
            rule_id=rule_id,
            domain="ops",
            condition_pattern="latency_spike",
            action_rule="drain_pool",
            regime_signature=reg,
            status="active",
        )
        report = hook.evaluate_tool_result(
            domain="ops",
            tool_name="drain_pool",
            result={"ok": False, "violations": ["drain_pool timeout"]},
            regime_signature=reg,
            run_id="run-hook",
        )
        assert rule_id in report.quarantined_rule_ids
        assert report.consolidation_id is not None

        store = SQLiteTransitionStore(db, env_id="env-replay")
        for _ in range(3):
            store.log_transition({"technical_limits": ["tier_1"]}, "scale_up", {"failed": False})

        db.upsert_regime_rule(
            rule_id="cand_scale",
            domain="ops",
            condition_pattern="load_high",
            action_rule="scale_up",
            regime_signature=reg,
            status="candidate",
        )
        replay = graph.replay_and_promote_candidate(
            "cand_scale",
            env_id="env-replay",
            min_support=3,
            retention_score=0.95,
            ood_pass_rate_delta=0.0,
            run_id="run-replay",
        )
        assert replay.promoted is True
        assert replay.new_status == "active"
    finally:
        db.close()


def test_api_retention_gate_rollback_and_consolidations(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from app.main import app

    isolated_db = DeltaCoreDB(f"sqlite:///{tmp_path / 'api_eval.db'}")
    orig_db = getattr(app.state, "db", None)
    orig_graph = getattr(app.state, "state_graph", None)
    orig_revisor = getattr(app.state, "rule_revisor", None)

    try:
        app.state.db = isolated_db
        app.state.state_graph = SymbolicStateGraph(isolated_db)
        app.state.rule_revisor = RuleRevisor(isolated_db)

        with TestClient(app) as client:
            reg = compute_regime_signature(["api_gate_v1"])
            env_id = f"env-api-gate-{uuid4().hex[:8]}"
            domain = f"api_eval_{uuid4().hex[:8]}"

            store = SQLiteTransitionStore(isolated_db, env_id=env_id)
            for _ in range(3):
                store.log_transition(
                    {"technical_limits": ["api_gate_v1"]},
                    "failover_db",
                    {"failed": False},
                )

            fail_id = f"cand_api_fail_{uuid4().hex[:8]}"
            isolated_db.upsert_regime_rule(
                rule_id=fail_id,
                domain=domain,
                condition_pattern="high_lag",
                action_rule="failover_db",
                regime_signature=reg,
                status="candidate",
            )
            fail_resp = client.post(
                f"/v1/rules/{fail_id}/promote",
                json={
                    "env_id": env_id,
                    "min_support": 3,
                    "retention_score": 0.65,
                    "ood_pass_rate_delta": -0.25,
                    "run_id": "api-fail-1",
                },
            )
            assert fail_resp.status_code == 200
            fail_data = fail_resp.json()
            assert fail_data["promoted"] is False
            assert fail_data["consolidation_id"]

            # Brand-new rule without a prior snapshot returns 404 on rollback.
            missing_rb = client.post(f"/v1/rules/{fail_id}/rollback")
            assert missing_rb.status_code == 404

            pass_id = f"cand_api_pass_{uuid4().hex[:8]}"
            isolated_db.upsert_regime_rule(
                rule_id=pass_id,
                domain=domain,
                condition_pattern="high_lag",
                action_rule="failover_db",
                regime_signature=reg,
                status="candidate",
            )
            pass_resp = client.post(
                f"/v1/rules/{pass_id}/promote",
                json={
                    "env_id": env_id,
                    "min_support": 3,
                    "retention_score": 0.96,
                    "ood_pass_rate_delta": 0.03,
                    "run_id": "api-pass-1",
                },
            )
            assert pass_resp.status_code == 200
            pass_data = pass_resp.json()
            assert pass_data["promoted"] is True
            assert pass_data["new_status"] == "active"
            assert pass_data["consolidation_id"]

            quarantine_resp = client.post(
                f"/v1/rules/{pass_id}/quarantine",
                json={"reason": "post_promote_regression", "run_id": "api-q-1"},
            )
            assert quarantine_resp.status_code == 200
            assert quarantine_resp.json()["status"] == "quarantined"

            rollback_resp = client.post(f"/v1/rules/{pass_id}/rollback")
            assert rollback_resp.status_code == 200
            assert rollback_resp.json()["status"] == "active"

            list_resp = client.get(f"/v1/consolidations/{domain}")
            assert list_resp.status_code == 200
            assert len(list_resp.json()) == 2
    finally:
        if orig_db is not None:
            app.state.db = orig_db
        if orig_graph is not None:
            app.state.state_graph = orig_graph
        if orig_revisor is not None:
            app.state.rule_revisor = orig_revisor
        isolated_db.close()