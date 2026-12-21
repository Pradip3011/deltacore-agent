"""Downgrades, quarantines, prunes, or retention-gates rules based on outcomes."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Literal
from uuid import uuid4

from app.memory.db import DeltaCoreDB, flat_rule_snapshot, utc_now_iso

FeedbackOutcome = Literal["success", "failure"]


class RuleNotFoundError(LookupError):
    """Raised when outcome feedback references an unknown rule_id."""


@dataclass(frozen=True)
class RuleRevisionResult:
    """Updated confidence, counts, and status after applying outcome feedback."""

    rule_id: str
    previous_status: str
    new_status: str
    previous_confidence: float
    new_confidence: float
    success_count: int
    failure_count: int
    regime_signature: str = "global"
    promoted: bool = False
    consolidation_id: str | None = None
    duplicate: bool = False


def _parse_evidence_ids(raw: str | None) -> list[str]:
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
    except (ValueError, TypeError):
        return []
    if not isinstance(parsed, list):
        return []
    return [str(item) for item in parsed if item]


def _audit(db, conn, event, payload, run_id=None, session_id=None):
    conn.execute(
        "INSERT INTO audit_logs (event_type, run_id, session_id, payload_json, created_at) VALUES (?, ?, ?, ?, ?)",
        (db.scrub_text(event), run_id, session_id, db.scrub_and_dump(payload), utc_now_iso()),
    )


def _unchanged(row, *, duplicate=False):
    return RuleRevisionResult(
        rule_id=row["rule_id"], previous_status=row["status"], new_status=row["status"],
        previous_confidence=row["confidence"], new_confidence=row["confidence"],
        success_count=row["success_count"], failure_count=row["failure_count"],
        regime_signature=row["regime_signature"], duplicate=duplicate,
    )


class RuleRevisor:
    """Adjusts symbolic rule confidence, quarantines drift, gates promotion, and prunes."""

    def __init__(
        self,
        db: DeltaCoreDB,
        *,
        downgrade_step: float = 0.25,
        success_boost: float = 0.05,
        downgrade_threshold: float = 0.65,
        prune_threshold: float = 0.25,
        max_failures_to_prune: int = 3,
        min_retention_score: float = 0.90,
        min_ood_delta: float = -0.05,
    ) -> None:
        for name, value in (("downgrade_step", downgrade_step), ("success_boost", success_boost),
                            ("downgrade_threshold", downgrade_threshold), ("prune_threshold", prune_threshold)):
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be in [0, 1].")
        if prune_threshold > downgrade_threshold:
            raise ValueError("prune_threshold must not exceed downgrade_threshold.")
        if max_failures_to_prune < 1:
            raise ValueError("max_failures_to_prune must be at least 1.")
        if not (0.0 <= min_retention_score <= 1.0):
            raise ValueError("min_retention_score must be between 0.0 and 1.0.")
        if not (-1.0 <= min_ood_delta <= 1.0):
            raise ValueError("min_ood_delta must be between -1.0 and 1.0.")
        self.db = db
        self.downgrade_step = max(0.0, float(downgrade_step))
        self.success_boost = max(0.0, float(success_boost))
        self.downgrade_threshold = float(downgrade_threshold)
        self.prune_threshold = float(prune_threshold)
        self.max_failures_to_prune = int(max_failures_to_prune)
        self.min_retention_score = float(min_retention_score)
        self.min_ood_delta = float(min_ood_delta)

    def apply_feedback(
        self,
        rule_id: str,
        *,
        outcome: FeedbackOutcome,
        reason: str = "",
        run_id: str | None = None,
        evidence_ids: list[str] | None = None,
        feedback_event_id: str | None = None,
    ) -> RuleRevisionResult:
        if outcome not in ("success", "failure"):
            raise ValueError("outcome must be 'success' or 'failure'.")
        clean_reason = self.db.scrub_text(reason)
        extra_evidence = [e for e in (evidence_ids or []) if e]
        if run_id:
            extra_evidence.append(f"run:{run_id}")

        with self.db.connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT * FROM rules WHERE rule_id = ?", (rule_id,)).fetchone()
            if row is None:
                raise RuleNotFoundError(f"Rule '{rule_id}' not found.")

            # A caller-supplied event ID is authoritative. Otherwise deduplicate
            # identical evidence sets within a run; anonymous feedback is legacy mode.
            identity = None
            if feedback_event_id is not None:
                if not feedback_event_id.strip():
                    raise ValueError("feedback_event_id cannot be blank.")
                identity = ["event", feedback_event_id]
            elif run_id or evidence_ids:
                identity = ["derived", run_id, sorted(set(evidence_ids or []))]
            if identity is not None:
                key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
                conn.execute("""CREATE TABLE IF NOT EXISTS rule_feedback_events (
                    rule_id TEXT NOT NULL, event_key TEXT NOT NULL, outcome TEXT NOT NULL,
                    created_at TEXT NOT NULL, PRIMARY KEY(rule_id, event_key))""")
                prior = conn.execute("SELECT outcome FROM rule_feedback_events WHERE rule_id=? AND event_key=?", (rule_id, key)).fetchone()
                if prior is not None:
                    if prior["outcome"] != outcome:
                        raise ValueError("Conflicting outcomes for the same feedback event.")
                    return _unchanged(row, duplicate=True)
                conn.execute("INSERT INTO rule_feedback_events VALUES (?, ?, ?, ?)", (rule_id, key, outcome, utc_now_iso()))

            prev_status = str(row["status"])
            prev_conf = float(row["confidence"])
            successes = int(row["success_count"])
            failures = int(row["failure_count"])
            regime_sig = str(row["regime_signature"] or "global")

            snapshot_json = flat_rule_snapshot(row)
            existing_evidence = _parse_evidence_ids(row["evidence_ids_json"])
            merged_evidence = list(dict.fromkeys([*existing_evidence, *extra_evidence]))
            evidence_json = self.db.scrub_and_dump(merged_evidence)

            if outcome == "failure":
                failures += 1
                new_conf = round(max(0.0, prev_conf - self.downgrade_step), 4)
                if prev_status == "pruned" or new_conf <= self.prune_threshold or failures >= self.max_failures_to_prune:
                    new_status = "pruned"
                elif prev_status == "quarantined":
                    new_status = "quarantined"
                elif new_conf < self.downgrade_threshold or prev_status == "active":
                    new_status = "downgraded"
                else:
                    new_status = prev_status
            else:
                successes += 1
                new_conf = round(min(1.0, prev_conf + self.success_boost), 4)
                if prev_status == "pruned":
                    new_status = "pruned"
                elif (prev_status == "downgraded" and new_conf >= self.downgrade_threshold
                      and not conn.execute("SELECT 1 FROM memory_policies_v32 WHERE domain=? AND regime_signature=?", (row["domain"], regime_sig)).fetchone()):
                    new_status = "active"
                else:
                    new_status = prev_status

            conn.execute(
                """
                UPDATE rules
                SET confidence = ?,
                    status = ?,
                    success_count = ?,
                    failure_count = ?,
                    evidence_ids_json = ?,
                    rollback_snapshot_json = ?,
                    updated_at = ?
                WHERE rule_id = ?
                """,
                (
                    new_conf,
                    new_status,
                    successes,
                    failures,
                    evidence_json,
                    snapshot_json,
                    utc_now_iso(),
                    rule_id,
                ),
            )

            _audit(self.db, conn,
                "rule_feedback_applied",
                {
                    "rule_id": rule_id,
                    "outcome": outcome,
                    "reason": clean_reason,
                    "regime_signature": regime_sig,
                    "evidence_ids": merged_evidence,
                    "previous_status": prev_status,
                    "new_status": new_status,
                    "previous_confidence": prev_conf,
                    "new_confidence": new_conf,
                },
                run_id=run_id,
            )
        return RuleRevisionResult(
            rule_id=rule_id,
            previous_status=prev_status,
            new_status=new_status,
            previous_confidence=prev_conf,
            new_confidence=new_conf,
            success_count=successes,
            failure_count=failures,
            regime_signature=regime_sig,
            promoted=(prev_status != "active" and new_status == "active"),
        )

    def quarantine_on_contradiction(
        self,
        rule_id: str,
        *,
        reason: str,
        run_id: str | None = None,
        evidence_ids: list[str] | None = None,
    ) -> RuleRevisionResult:
        """Quarantine a rule due to unlabelled drift/contradiction without bumping failures."""
        clean_reason = self.db.scrub_text(reason)
        extra_evidence = [e for e in (evidence_ids or []) if e]
        if run_id:
            extra_evidence.append(f"run:{run_id}")

        with self.db.connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT * FROM rules WHERE rule_id = ?", (rule_id,)).fetchone()
            if row is None:
                raise RuleNotFoundError(f"Rule '{rule_id}' not found.")

            prev_status = str(row["status"])
            prev_conf = float(row["confidence"])
            successes = int(row["success_count"])
            failures = int(row["failure_count"])
            regime_sig = str(row["regime_signature"] or "global")

            snapshot_json = flat_rule_snapshot(row)
            existing_evidence = _parse_evidence_ids(row["evidence_ids_json"])
            merged_evidence = list(dict.fromkeys([*existing_evidence, *extra_evidence]))
            evidence_json = self.db.scrub_and_dump(merged_evidence)
            new_status = "pruned" if prev_status == "pruned" else "quarantined"
            if (new_status == prev_status and row["quarantine_reason"] == clean_reason
                    and merged_evidence == existing_evidence):
                return _unchanged(row, duplicate=True)

            conn.execute(
                """
                UPDATE rules
                SET status = ?,
                    quarantine_reason = ?,
                    evidence_ids_json = ?,
                    rollback_snapshot_json = ?,
                    updated_at = ?
                WHERE rule_id = ?
                """,
                (
                    new_status,
                    clean_reason,
                    evidence_json,
                    snapshot_json,
                    utc_now_iso(),
                    rule_id,
                ),
            )

            _audit(self.db, conn,
                "rule_quarantined",
                {
                    "rule_id": rule_id,
                    "reason": clean_reason,
                    "regime_signature": regime_sig,
                    "evidence_ids": merged_evidence,
                    "previous_status": prev_status,
                    "new_status": new_status,
                },
                run_id=run_id,
            )
        return RuleRevisionResult(
            rule_id=rule_id,
            previous_status=prev_status,
            new_status=new_status,
            previous_confidence=prev_conf,
            new_confidence=prev_conf,
            success_count=successes,
            failure_count=failures,
            regime_signature=regime_sig,
            promoted=False,
        )

    def promote_with_retention_gate(
        self,
        rule_id: str,
        *,
        regime_chain: list[str],
        anchor_regime_signature: str,
        target_regime_signature: str,
        retention_score: float,
        ood_pass_rate_delta: float,
        transfer_delta: float = 0.0,
        promoted_confidence: float | None = None,
        reason: str = "retention_gate",
        run_id: str | None = None,
        session_id: str | None = None,
        evidence_ids: list[str] | None = None,
    ) -> RuleRevisionResult:
        """Promote a rule to active only if it passes retention and OOD-delta gates."""
        for name, value, low, high in (
            ("retention_score", retention_score, 0, 1),
            ("ood_pass_rate_delta", ood_pass_rate_delta, -1, 1),
            ("transfer_delta", transfer_delta, -1, 1),
        ):
            if isinstance(value, bool) or not math.isfinite(value) or not low <= value <= high:
                raise ValueError(f"{name} outside permitted range.")
        if promoted_confidence is not None and (not math.isfinite(promoted_confidence) or not 0 <= promoted_confidence <= 1):
            raise ValueError("promoted_confidence must be in [0, 1].")
        clean_reason = self.db.scrub_text(reason)
        extra_evidence = [e for e in (evidence_ids or []) if e]
        if run_id:
            extra_evidence.append(f"run:{run_id}")

        passed = self.db.passes_retention_gate(
            retention_score=retention_score,
            ood_pass_rate_delta=ood_pass_rate_delta,
            min_retention=self.min_retention_score,
            min_delta=self.min_ood_delta,
        )

        with self.db.connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT * FROM rules WHERE rule_id = ?", (rule_id,)).fetchone()
            if row is None:
                raise RuleNotFoundError(f"Rule '{rule_id}' not found.")

            if (target_regime_signature or "global") != row["regime_signature"]:
                raise ValueError("Cannot change a rule's regime through promotion; create a target candidate.")
            if row["status"] in {"pruned", "quarantined", "archived"}:
                return _unchanged(row)
            if passed and row["status"] != "active" and conn.execute("SELECT 1 FROM memory_policies_v32 WHERE domain=? AND regime_signature=?", (row["domain"], row["regime_signature"])).fetchone():
                return _unchanged(row)
            if passed and row["status"] == "active":
                return _unchanged(row)
            domain = str(row["domain"])
            prev_status = str(row["status"])
            prev_conf = float(row["confidence"])
            successes = int(row["success_count"])
            failures = int(row["failure_count"])

            snapshot_json = flat_rule_snapshot(row)
            existing_evidence = _parse_evidence_ids(row["evidence_ids_json"])
            merged_evidence = list(dict.fromkeys([*existing_evidence, *extra_evidence]))
            evidence_json = self.db.scrub_and_dump(merged_evidence)

            if passed:
                new_status = "active"
                new_conf = (
                    round(max(0.0, min(1.0, float(promoted_confidence))), 4)
                    if promoted_confidence is not None
                    else round(min(1.0, max(prev_conf, self.downgrade_threshold) + self.success_boost), 4)
                )
                quarantine_reason = None
                rollback_count = 0
            else:
                new_status = "pruned" if prev_status == "pruned" else "quarantined"
                new_conf = prev_conf
                quarantine_reason = (
                    f"{clean_reason}: retention={retention_score:.4f} "
                    f"(floor={self.min_retention_score:.4f}), "
                    f"ood_delta={ood_pass_rate_delta:.4f} (floor={self.min_ood_delta:.4f})"
                )
                rollback_count = 1 if prev_status == "active" else 0

            conn.execute(
                """
                UPDATE rules
                SET confidence = ?,
                    status = ?,
                    regime_signature = ?,
                    quarantine_reason = ?,
                    evidence_ids_json = ?,
                    rollback_snapshot_json = ?,
                    updated_at = ?
                WHERE rule_id = ?
                """,
                (
                    new_conf,
                    new_status,
                    self.db.scrub_text(target_regime_signature or "global"),
                    quarantine_reason,
                    evidence_json,
                    snapshot_json,
                    utc_now_iso(),
                    rule_id,
                ),
            )

            consolidation_id = str(uuid4())
            record_status = "promoted" if passed else "quarantined_by_retention_gate"
            conn.execute("""INSERT INTO consolidation_runs (
                consolidation_id, domain, regime_chain_json, target_regime_signature,
                anchor_regime_signature, retention_score, ood_pass_rate_delta, transfer_delta,
                quarantined_rules_json, rollback_count, promoted, status, run_id, session_id, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""", (
                consolidation_id, self.db.scrub_text(domain), self.db.scrub_and_dump(regime_chain),
                self.db.scrub_text(target_regime_signature), self.db.scrub_text(anchor_regime_signature),
                retention_score, ood_pass_rate_delta, transfer_delta,
                self.db.scrub_and_dump([] if passed else [rule_id]), rollback_count,
                int(passed), record_status, run_id, session_id, utc_now_iso(),
            ))
            _audit(self.db, conn, "consolidation_recorded", {
                "consolidation_id": consolidation_id, "domain": domain,
                "target_regime_signature": target_regime_signature,
                "anchor_regime_signature": anchor_regime_signature,
                "retention_score": retention_score, "ood_pass_rate_delta": ood_pass_rate_delta,
                "transfer_delta": transfer_delta, "rollback_count": rollback_count,
                "promoted": passed, "status": record_status,
            }, run_id, session_id)

        return RuleRevisionResult(
            rule_id=rule_id,
            previous_status=prev_status,
            new_status=new_status,
            previous_confidence=prev_conf,
            new_confidence=new_conf,
            success_count=successes,
            failure_count=failures,
            regime_signature=target_regime_signature or "global",
            promoted=passed,
            consolidation_id=consolidation_id,
        )