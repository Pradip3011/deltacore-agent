"""DeltaCore V3.0: transactional incremental trace consolidation."""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Any

from app.memory.db import DeltaCoreDB, compute_regime_signature, flat_rule_snapshot, utc_now_iso
from app.memory.rule_revision import RuleRevisor


@dataclass(frozen=True)
class ConsolidationResult:
    # Legacy field: newly created candidates or actual gated promotions.
    promoted_rule_ids: list[str]
    skipped_groups: int
    total_transitions: int
    quarantined_rule_ids: list[str] = field(default_factory=list)
    consolidation_id: str | None = None
    created_candidate_ids: list[str] = field(default_factory=list)
    preserved_rule_ids: list[str] = field(default_factory=list)
    unknown_transitions: int = 0
    checkpoint: int = 0
    scanned_transitions: int = 0
    deferred_rule_ids: list[str] = field(default_factory=list)


def _outcome(value: Any) -> str:
    if not isinstance(value, dict):
        return "unknown"
    if (value.get("failed") is True or value.get("ok") is False
            or value.get("invariant_ok") is False or value.get("violations")):
        return "failure"
    if value.get("ok") is True or value.get("failed") is False:
        return "success"
    return "unknown"


def _load(raw: str) -> Any:
    return json.loads(raw)


def _dedupe(items):
    return list(dict.fromkeys(items))


class TraceConsolidator:
    """Incremental evidence ledger with atomic rule updates and cursor advancement."""

    def __init__(self, db: DeltaCoreDB, *, min_support: int = 3,
                 default_confidence: float = 0.7,
                 revisor: RuleRevisor | None = None) -> None:
        self.db = db
        self.min_support = max(1, int(min_support))
        self.default_confidence = float(default_confidence)
        if not math.isfinite(self.default_confidence) or not 0 <= self.default_confidence <= 1:
            raise ValueError("Invalid default confidence")
        self.revisor = revisor or RuleRevisor(db)

    def consolidate_env(
        self, *, env_id: str, domain: str, regime_signature: str | None = None,
        condition_pattern: str = "repeated_verified_transition",
        status: str = "candidate", evidence_prefix: str = "trace",
        anchor_regime_signature: str | None = None,
        regime_chain: list[str] | None = None,
        retention_score: float | None = None,
        ood_pass_rate_delta: float | None = None,
        transfer_delta: float = 0.0, run_id: str | None = None,
    ) -> ConsolidationResult:
        env_id, domain = env_id.strip(), domain.strip()
        regime_signature = (regime_signature or "").strip() or None
        if not env_id or not domain:
            raise ValueError("env_id and domain are required")
        if status not in {"candidate", "active"}:
            raise ValueError("Unsupported initial status")
        gated = retention_score is not None and ood_pass_rate_delta is not None
        if (retention_score is None) != (ood_pass_rate_delta is None):
            raise ValueError("Both retention metrics are required")
        if gated and not (0 <= retention_score <= 1 and -1 <= ood_pass_rate_delta <= 1):
            raise ValueError("Invalid retention metrics")
        if not math.isfinite(transfer_delta):
            raise ValueError("Invalid transfer delta")

        # Separate cursors for all-regime and regime-specific consumers.
        scope = regime_signature or "*"
        created, preserved, quarantined, promoted = [], [], [], []
        matched = unknown = skipped = scanned = 0
        gate_candidates = []
        deferred = []
        with self.db.connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS consolidation_evidence_v3 (
                    env_id TEXT NOT NULL, domain TEXT NOT NULL,
                    regime TEXT NOT NULL, action TEXT NOT NULL,
                    transition_id INTEGER NOT NULL, outcome TEXT NOT NULL,
                    PRIMARY KEY(env_id, domain, transition_id)
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_consolidation_evidence_group_v3
                ON consolidation_evidence_v3(domain, regime, action, outcome)
            """)
            conn.execute("""CREATE TABLE IF NOT EXISTS memory_deferred_v32 (
                rule_id TEXT PRIMARY KEY, domain TEXT NOT NULL, regime TEXT NOT NULL,
                action TEXT NOT NULL, env_id TEXT NOT NULL, condition_pattern TEXT NOT NULL,
                evidence_prefix TEXT NOT NULL, created_at TEXT NOT NULL)""")
            # Legacy activation remains available only for domains without a policy.
            if (gated or status == "active") and conn.execute(
                "SELECT 1 FROM memory_policies_v32 WHERE domain=? LIMIT 1",
                (self.db.scrub_text(domain),)).fetchone():
                raise ValueError("Managed memory requires independent holdout promotion")
            row = conn.execute(
                "SELECT last_transition_id FROM consolidation_checkpoints "
                "WHERE env_id=? AND domain=? AND regime_signature=?",
                (env_id, domain, scope),
            ).fetchone()
            start = cursor = int(row[0]) if row else 0
            affected = set()
            while True:
                page = conn.execute(
                    "SELECT id,state_json,action,next_state_json FROM state_transitions "
                    "WHERE env_id=? AND id>? ORDER BY id LIMIT 1000",
                    (env_id, cursor),
                ).fetchall()
                if not page:
                    break
                for tx in page:
                    cursor = int(tx["id"])
                    scanned += 1
                    state = _load(tx["state_json"])
                    action = str(tx["action"] or "").strip()
                    limits = state.get("technical_limits") if isinstance(state, dict) else None
                    regime = compute_regime_signature(limits if isinstance(limits, list) else None)
                    if not action or (regime_signature and regime != regime_signature):
                        continue
                    matched += 1
                    outcome = _outcome(_load(tx["next_state_json"]))
                    unknown += outcome == "unknown"
                    conn.execute(
                        "INSERT OR IGNORE INTO consolidation_evidence_v3 VALUES (?,?,?,?,?,?)",
                        (env_id, domain, regime, action, cursor, outcome),
                    )
                    affected.add((regime, action))

            pending = conn.execute(
                "SELECT * FROM memory_deferred_v32 WHERE domain=? AND env_id=? "
                "AND (? IS NULL OR regime=?) ORDER BY created_at,rule_id",
                (domain, env_id, regime_signature, regime_signature)).fetchall()
            pending_by_group = {(r["regime"], r["action"]): r for r in pending}
            groups = list(pending_by_group) + sorted(affected - set(pending_by_group))
            for regime, action in groups:
                queued = pending_by_group.get((regime, action))
                group_condition = queued["condition_pattern"] if queued else condition_pattern
                group_prefix = queued["evidence_prefix"] if queued else evidence_prefix
                evidence = conn.execute(
                    "SELECT transition_id,outcome FROM consolidation_evidence_v3 "
                    "WHERE domain=? AND regime=? AND action=? ORDER BY transition_id",
                    (domain, regime, action),
                ).fetchall()
                successes = sum(e["outcome"] == "success" for e in evidence)
                failures = sum(e["outcome"] == "failure" for e in evidence)
                digest = hashlib.sha256(json.dumps(
                    {"domain": domain, "regime": regime, "action": action},
                    sort_keys=True,
                ).encode("utf-8")).hexdigest()[:12]
                rid = f"auto-{domain}-{digest}"
                old = conn.execute("SELECT * FROM rules WHERE rule_id=?", (rid,)).fetchone()
                ids = [f"{group_prefix}:id:{e['transition_id']}" for e in evidence]
                if old is None:
                    if successes < self.min_support:
                        skipped += 1
                        continue
                    initial = "quarantined" if failures else ("candidate" if gated else status)
                    policy = conn.execute(
                        "SELECT max_operational_rules FROM memory_policies_v32 WHERE domain=? AND regime_signature=?",
                        (self.db.scrub_text(domain), regime)).fetchone()
                    if initial != "quarantined" and policy is not None:
                        count = conn.execute(
                            "SELECT COUNT(*) FROM rules WHERE domain=? AND regime_signature=? "
                            "AND status IN ('active','candidate','downgraded')",
                            (self.db.scrub_text(domain), regime)).fetchone()[0]
                        if count >= policy[0]:
                            conn.execute("INSERT OR IGNORE INTO memory_deferred_v32 VALUES(?,?,?,?,?,?,?,?)",
                                (rid, domain, regime, action, env_id, self.db.scrub_text(group_condition),
                                 group_prefix, utc_now_iso()))
                            deferred.append(rid)
                            continue
                    conn.execute("""
                        INSERT INTO rules(rule_id,domain,condition_pattern,action_rule,
                            confidence,status,source_session_id,regime_signature,
                            quarantine_reason,evidence_ids_json,created_at,updated_at)
                        VALUES(?,?,?,?,?,?,?,?,?,?,?,?)
                    """, (rid, self.db.scrub_text(domain),
                          self.db.scrub_text(group_condition), self.db.scrub_text(action),
                          self.default_confidence, initial, env_id, regime,
                          "conflicting_transition_outcomes_in_replay_bucket" if failures else None,
                          self.db.scrub_and_dump(ids), utc_now_iso(), utc_now_iso()))
                    if failures:
                        quarantined.append(rid)
                    elif initial == "candidate":
                        created.append(rid)
                    else:
                        promoted.append(rid)
                else:
                    identity = (self.db.scrub_text(domain), self.db.scrub_text(action), regime)
                    if identity != (old["domain"], old["action_rule"], old["regime_signature"]):
                        raise ValueError("Rule identity collision")
                    prior = _load(old["evidence_ids_json"])
                    if not isinstance(prior, list):
                        raise ValueError("Invalid stored evidence")
                    merged = self.db.scrub_and_dump(_dedupe(prior + ids))
                    if failures and old["status"] not in {"quarantined", "pruned"}:
                        conn.execute("""
                            UPDATE rules SET status='quarantined',quarantine_reason=?,
                                evidence_ids_json=?,rollback_snapshot_json=?,updated_at=?
                            WHERE rule_id=?
                        """, ("conflicting_transition_outcomes_in_replay_bucket",
                              merged, flat_rule_snapshot(old), utc_now_iso(), rid))
                        quarantined.append(rid)
                    else:
                        if merged != old["evidence_ids_json"]:
                            conn.execute("UPDATE rules SET evidence_ids_json=?,updated_at=? WHERE rule_id=?",
                                         (merged, utc_now_iso(), rid))
                        preserved.append(rid)

                # A materialized rule (including quarantine) resolves its pending admission.
                conn.execute("DELETE FROM memory_deferred_v32 WHERE rule_id=?", (rid,))

            if cursor > start:
                self.db.advance_consolidation_checkpoint(
                    env_id=env_id, domain=domain, regime_signature=scope,
                    expected_id=start, last_transition_id=cursor, conn=conn,
                )
            if scanned or created or quarantined or promoted:
                conn.execute(
                    "INSERT INTO audit_logs(event_type,run_id,session_id,payload_json,created_at) "
                    "VALUES(?,?,?,?,?)",
                    ("trace_consolidation_completed", run_id, env_id,
                     self.db.scrub_and_dump({
                         "env_id": env_id, "domain": domain, "regime_signature": regime_signature,
                         "promoted_rule_ids": created + promoted,
                         "quarantined_rule_ids": quarantined, "skipped_groups": skipped,
                         "total_transitions": matched, "scanned_transitions": scanned,
                         "unknown_transitions": unknown, "checkpoint": cursor,
                         "preserved_rule_ids": preserved, "deferred_rule_ids": deferred,
                     }), utc_now_iso()),
                )
            if gated:
                # Legacy explicit retention-gate API; retry pending candidates
                # even when the evidence cursor has not advanced.
                query = "SELECT rule_id,regime_signature FROM rules WHERE domain=? AND status='candidate' AND source_session_id=?"
                params = [self.db.scrub_text(domain), env_id]
                if regime_signature:
                    query += " AND regime_signature=?"
                    params.append(regime_signature)
                gate_candidates = [(r[0], r[1]) for r in conn.execute(query, params)
                                   if r[0].startswith(f"auto-{domain}-")]

        consolidation_id = None
        for rid, regime in gate_candidates:
            anchor = anchor_regime_signature or regime
            rev = self.revisor.promote_with_retention_gate(
                rid, regime_chain=_dedupe(regime_chain or [anchor, regime]),
                anchor_regime_signature=anchor, target_regime_signature=regime,
                retention_score=retention_score, ood_pass_rate_delta=ood_pass_rate_delta,
                transfer_delta=transfer_delta, promoted_confidence=self.default_confidence,
                reason="trace_consolidation_retention_gate", run_id=run_id,
                session_id=env_id,
            )
            consolidation_id = rev.consolidation_id or consolidation_id
            if rev.promoted:
                promoted.append(rid)
            elif rev.new_status == "quarantined":
                quarantined.append(rid)

        return ConsolidationResult(
            promoted_rule_ids=_dedupe(promoted if gated else created + promoted),
            skipped_groups=skipped, total_transitions=matched,
            quarantined_rule_ids=_dedupe(quarantined), consolidation_id=consolidation_id,
            created_candidate_ids=created, preserved_rule_ids=preserved,
            unknown_transitions=unknown, checkpoint=cursor, scanned_transitions=scanned,
            deferred_rule_ids=deferred,
        )
