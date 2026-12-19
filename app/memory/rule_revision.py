"""Downgrades, quarantines, or prunes failed rules based on outcome feedback."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Literal

from app.memory.db import DeltaCoreDB, utc_now_iso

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


class RuleRevisor:
    """Adjusts symbolic rule confidence, quarantines drift, and prunes failing rules."""

    def __init__(
        self,
        db: DeltaCoreDB,
        *,
        downgrade_step: float = 0.25,
        success_boost: float = 0.05,
        downgrade_threshold: float = 0.65,
        prune_threshold: float = 0.25,
        max_failures_to_prune: int = 3,
    ) -> None:
        self.db = db
        self.downgrade_step = downgrade_step
        self.success_boost = success_boost
        self.downgrade_threshold = downgrade_threshold
        self.prune_threshold = prune_threshold
        self.max_failures_to_prune = max_failures_to_prune

    def apply_feedback(
        self,
        rule_id: str,
        *,
        outcome: FeedbackOutcome,
        reason: str = "",
        run_id: str | None = None,
        evidence_ids: list[str] | None = None,
    ) -> RuleRevisionResult:
        clean_reason = self.db.scrub_text(reason)
        extra_evidence = [e for e in (evidence_ids or []) if e]
        if run_id:
            extra_evidence.append(f"run:{run_id}")

        with self.db.connection() as conn:
            row = conn.execute("SELECT * FROM rules WHERE rule_id = ?", (rule_id,)).fetchone()
            if row is None:
                raise RuleNotFoundError(f"Rule '{rule_id}' not found.")

            prev_status = str(row["status"])
            prev_conf = float(row["confidence"])
            successes = int(row["success_count"])
            failures = int(row["failure_count"])
            regime_sig = str(row["regime_signature"] or "global")

            snapshot_json = json.dumps(dict(row), ensure_ascii=False, sort_keys=True)
            existing_evidence = json.loads(row["evidence_ids_json"] or "[]")
            merged_evidence = list(dict.fromkeys([*existing_evidence, *extra_evidence]))
            evidence_json = self.db.scrub_and_dump(merged_evidence)

            if outcome == "failure":
                failures += 1
                new_conf = round(max(0.0, prev_conf - self.downgrade_step), 4)
                if new_conf <= self.prune_threshold or failures >= self.max_failures_to_prune:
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
                elif prev_status == "downgraded" and new_conf >= self.downgrade_threshold:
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

        self.db.log_audit(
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
            row = conn.execute("SELECT * FROM rules WHERE rule_id = ?", (rule_id,)).fetchone()
            if row is None:
                raise RuleNotFoundError(f"Rule '{rule_id}' not found.")

            prev_status = str(row["status"])
            prev_conf = float(row["confidence"])
            successes = int(row["success_count"])
            failures = int(row["failure_count"])
            regime_sig = str(row["regime_signature"] or "global")

            snapshot_json = json.dumps(dict(row), ensure_ascii=False, sort_keys=True)
            existing_evidence = json.loads(row["evidence_ids_json"] or "[]")
            merged_evidence = list(dict.fromkeys([*existing_evidence, *extra_evidence]))
            evidence_json = self.db.scrub_and_dump(merged_evidence)
            new_status = "pruned" if prev_status == "pruned" else "quarantined"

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

        self.db.log_audit(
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
        )