"""Cross-session rule transfer, replay promotion gates, and >= 60% context compaction via symbolic rules."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

from app.memory.db import DeltaCoreDB, SQLiteTransitionStore, compute_regime_signature, utc_now_iso


def _canonical_action_key(action_text: str) -> str:
    """Extract a canonical action identifier from a raw action or descriptive rule string."""
    cleaned = (action_text or "").strip().lower()
    if not cleaned:
        return ""
    if ":" in cleaned:
        prefix, _, _ = cleaned.partition(":")
        prefix = prefix.strip()
        if prefix and " " not in prefix:
            return prefix
    return cleaned


def _parse_evidence_ids(raw: Any) -> list[str]:
    if not raw:
        return []
    try:
        parsed = json.loads(raw) if isinstance(raw, str) else raw
    except (ValueError, TypeError):
        return []
    if not isinstance(parsed, list):
        return []
    return [str(item) for item in parsed if item]


def _dedupe_preserve_order(items: list[str]) -> list[str]:
    return list(dict.fromkeys(item for item in items if item))


@dataclass(frozen=True)
class CompactionResult:
    """Compact symbolic representation and measured byte-level reduction ratio."""

    domain: str
    regime_signature: str
    active_rules: list[dict[str, Any]]
    compacted_payload: dict[str, Any]
    raw_chars: int
    compacted_chars: int
    reduction_ratio: float


@dataclass(frozen=True)
class ReplayGateResult:
    """Outcome of replaying a candidate rule against historical transitions."""

    rule_id: str
    promoted: bool
    previous_status: str
    new_status: str
    matched_transitions: int
    failed_transitions: int
    pass_rate: float
    reason: str
    evidence_ids: list[str]
    consolidation_id: str | None = None


class SymbolicStateGraph:
    """Stores verified cross-session rules in SQLite and compacts verbose history."""

    def __init__(self, db: DeltaCoreDB) -> None:
        self.db = db

    def record_rule(
        self,
        *,
        domain: str,
        condition_pattern: str,
        action_rule: str,
        confidence: float = 0.85,
        source_session_id: str | None = None,
        rule_id: str | None = None,
        regime_signature: str = "global",
        evidence_ids: list[str] | None = None,
    ) -> str:
        """Persist or replace a verified symbolic rule after PII scrubbing."""
        if not (math.isfinite(confidence) and 0.0 <= confidence <= 1.0):
            raise ValueError("confidence must be a finite number between 0.0 and 1.0.")

        rid = rule_id or str(uuid4())
        now = utc_now_iso()
        clean_domain = self.db.scrub_text(domain.strip())
        clean_cond = self.db.scrub_text(condition_pattern.strip())
        clean_action = self.db.scrub_text(action_rule.strip())
        clean_regime = self.db.scrub_text((regime_signature or "global").strip())
        evidence_json = self.db.scrub_and_dump(_dedupe_preserve_order(evidence_ids or []))

        with self.db.connection() as conn:
            existing = conn.execute(
                "SELECT * FROM rules WHERE rule_id = ?",
                (rid,),
            ).fetchone()
            snapshot_json = (
                json.dumps(dict(existing), ensure_ascii=False, sort_keys=True)
                if existing is not None
                else None
            )
            conn.execute(
                """
                INSERT INTO rules (
                    rule_id, domain, condition_pattern, action_rule,
                    confidence, status, success_count, failure_count,
                    source_session_id, regime_signature, quarantine_reason,
                    evidence_ids_json, rollback_snapshot_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, 'active', 0, 0, ?, ?, NULL, ?, ?, ?, ?)
                ON CONFLICT(rule_id) DO UPDATE SET
                    domain = excluded.domain,
                    condition_pattern = excluded.condition_pattern,
                    action_rule = excluded.action_rule,
                    confidence = excluded.confidence,
                    status = 'active',
                    source_session_id = COALESCE(excluded.source_session_id, rules.source_session_id),
                    regime_signature = excluded.regime_signature,
                    quarantine_reason = NULL,
                    evidence_ids_json = excluded.evidence_ids_json,
                    rollback_snapshot_json = excluded.rollback_snapshot_json,
                    updated_at = excluded.updated_at
                """,
                (
                    rid,
                    clean_domain,
                    clean_cond,
                    clean_action,
                    float(confidence),
                    source_session_id,
                    clean_regime,
                    evidence_json,
                    snapshot_json,
                    now,
                    now,
                ),
            )
        self.db.log_audit(
            "rule_recorded",
            {
                "rule_id": rid,
                "domain": clean_domain,
                "regime_signature": clean_regime,
                "confidence": float(confidence),
            },
            session_id=source_session_id,
        )
        return rid

    def get_rule(self, rule_id: str) -> dict[str, Any] | None:
        with self.db.connection() as conn:
            row = conn.execute("SELECT * FROM rules WHERE rule_id = ?", (rule_id,)).fetchone()
        return dict(row) if row is not None else None

    def list_candidates(
        self,
        *,
        domain: str | None = None,
        regime_signature: str | None = None,
    ) -> list[dict[str, Any]]:
        """List unpromoted candidate rules awaiting replay verification."""
        clauses = ["status = 'candidate'"]
        params: list[Any] = []
        if domain is not None:
            clauses.append("domain = ?")
            params.append(domain.strip())
        if regime_signature is not None:
            clauses.append("regime_signature = ?")
            params.append(regime_signature.strip())
        where_sql = " AND ".join(clauses)
        with self.db.connection() as conn:
            rows = conn.execute(
                f"SELECT * FROM rules WHERE {where_sql} ORDER BY updated_at DESC",
                params,
            ).fetchall()
        return [dict(row) for row in rows]

    def replay_and_promote_candidate(
        self,
        rule_id: str,
        *,
        env_id: str,
        min_support: int = 3,
        min_pass_rate: float = 1.0,
        promoted_confidence: float | None = None,
        run_id: str | None = None,
        anchor_regime_signature: str | None = None,
        regime_chain: list[str] | None = None,
        retention_score: float | None = None,
        ood_pass_rate_delta: float | None = None,
        min_retention_score: float = 0.90,
        min_ood_delta: float = -0.05,
    ) -> ReplayGateResult:
        """Replay a candidate rule against stored transitions before promoting to 'active'."""
        rule = self.get_rule(rule_id)
        if rule is None:
            raise ValueError(f"Rule not found: {rule_id!r}")

        prev_status = str(rule["status"])
        if prev_status != "candidate":
            return ReplayGateResult(
                rule_id=rule_id,
                promoted=False,
                previous_status=prev_status,
                new_status=prev_status,
                matched_transitions=0,
                failed_transitions=0,
                pass_rate=0.0,
                reason=f"Rule status is '{prev_status}', expected 'candidate'.",
                evidence_ids=[],
            )

        has_retention_gate = retention_score is not None and ood_pass_rate_delta is not None
        gate_retention = 0.0
        gate_ood_delta = 0.0
        if has_retention_gate:
            gate_retention = float(retention_score)
            gate_ood_delta = float(ood_pass_rate_delta)
            if not (math.isfinite(gate_retention) and math.isfinite(gate_ood_delta)):
                raise ValueError("retention_score and ood_pass_rate_delta must be finite numbers.")

        store = SQLiteTransitionStore(self.db, env_id=env_id)
        transitions = store.get_all_transitions()
        target_regime = str(rule.get("regime_signature") or "global")
        target_action = str(rule["action_rule"]).strip()
        target_action_key = _canonical_action_key(target_action)

        matched = 0
        failed = 0
        replay_evidence: list[str] = []

        for idx, item in enumerate(transitions):
            state = item.get("state") or {}
            action = str(item.get("action") or "").strip()
            limits = state.get("technical_limits") if isinstance(state, dict) else None
            tx_regime = compute_regime_signature(limits if isinstance(limits, list) else None)
            action_matches = (
                action == target_action
                or (target_action_key and _canonical_action_key(action) == target_action_key)
            )
            if tx_regime != target_regime or not action_matches:
                continue

            matched += 1
            next_state = item.get("next_state") if isinstance(item.get("next_state"), dict) else {}
            if bool(next_state.get("failed")):
                failed += 1
                replay_evidence.append(f"replay_fail:{env_id}:{idx}")
            else:
                replay_evidence.append(f"replay_ok:{env_id}:{idx}")

        pass_rate = 0.0 if matched == 0 else (matched - failed) / matched
        replay_passed = matched >= max(1, int(min_support)) and pass_rate >= float(min_pass_rate)

        retention_passed = True
        if has_retention_gate:
            retention_passed = self.db.passes_retention_gate(
                retention_score=gate_retention,
                ood_pass_rate_delta=gate_ood_delta,
                min_retention=min_retention_score,
                min_delta=min_ood_delta,
            )

        passed = replay_passed and retention_passed
        existing_evidence = _parse_evidence_ids(rule.get("evidence_ids_json"))
        merged_evidence = _dedupe_preserve_order(existing_evidence + replay_evidence)

        if not passed:
            if not replay_passed:
                reason = (
                    f"Replay gate rejected: matched={matched} (min={min_support}), "
                    f"failed={failed}, pass_rate={pass_rate:.2f} (min={min_pass_rate:.2f})."
                )
            else:
                reason = (
                    f"Retention gate rejected: retention={gate_retention:.4f} "
                    f"(min={min_retention_score:.4f}), ood_delta={gate_ood_delta:.4f} "
                    f"(min={min_ood_delta:.4f})."
                )

            consolidation_id: str | None = None
            if has_retention_gate:
                anchor = anchor_regime_signature or target_regime
                chain = _dedupe_preserve_order(
                    regime_chain or ([anchor] if anchor == target_regime else [anchor, target_regime])
                )
                consolidation_id = self.db.record_consolidation_run(
                    domain=str(rule["domain"]),
                    regime_chain=chain,
                    target_regime_signature=target_regime,
                    anchor_regime_signature=anchor,
                    retention_score=gate_retention,
                    ood_pass_rate_delta=gate_ood_delta,
                    transfer_delta=round(pass_rate - min_pass_rate, 4),
                    quarantined_rules=[rule_id],
                    rollback_count=0,
                    promoted=False,
                    status="replay_retention_rejected",
                    run_id=run_id,
                    session_id=env_id,
                )

            self.db.log_audit(
                "candidate_replay_rejected",
                {
                    "rule_id": rule_id,
                    "env_id": env_id,
                    "matched_transitions": matched,
                    "failed_transitions": failed,
                    "pass_rate": round(pass_rate, 4),
                    "retention_passed": retention_passed,
                    "consolidation_id": consolidation_id,
                    "reason": reason,
                },
                run_id=run_id,
                session_id=env_id,
            )
            return ReplayGateResult(
                rule_id=rule_id,
                promoted=False,
                previous_status=prev_status,
                new_status=prev_status,
                matched_transitions=matched,
                failed_transitions=failed,
                pass_rate=round(pass_rate, 4),
                reason=reason,
                evidence_ids=replay_evidence,
                consolidation_id=consolidation_id,
            )

        now = utc_now_iso()
        raw_conf = float(promoted_confidence) if promoted_confidence is not None else float(rule["confidence"])
        if not math.isfinite(raw_conf):
            raise ValueError("promoted_confidence must be a finite number.")
        new_conf = round(max(0.0, min(1.0, raw_conf)), 4)
        snapshot_json = json.dumps(rule, ensure_ascii=False, sort_keys=True)

        with self.db.connection() as conn:
            conn.execute(
                """
                UPDATE rules
                SET status = 'active',
                    confidence = ?,
                    evidence_ids_json = ?,
                    rollback_snapshot_json = ?,
                    updated_at = ?
                WHERE rule_id = ?
                """,
                (
                    new_conf,
                    self.db.scrub_and_dump(merged_evidence),
                    snapshot_json,
                    now,
                    rule_id,
                ),
            )

        consolidation_id = None
        if has_retention_gate:
            anchor = anchor_regime_signature or target_regime
            chain = _dedupe_preserve_order(
                regime_chain or ([anchor] if anchor == target_regime else [anchor, target_regime])
            )
            consolidation_id = self.db.record_consolidation_run(
                domain=str(rule["domain"]),
                regime_chain=chain,
                target_regime_signature=target_regime,
                anchor_regime_signature=anchor,
                retention_score=gate_retention,
                ood_pass_rate_delta=gate_ood_delta,
                transfer_delta=round(pass_rate - min_pass_rate, 4),
                quarantined_rules=[],
                rollback_count=0,
                promoted=True,
                status="promoted_after_replay",
                run_id=run_id,
                session_id=env_id,
            )

        reason = (
            f"Promoted after replay: matched={matched}, failed={failed}, "
            f"pass_rate={pass_rate:.2f}."
        )
        self.db.log_audit(
            "candidate_promoted_after_replay",
            {
                "rule_id": rule_id,
                "env_id": env_id,
                "matched_transitions": matched,
                "failed_transitions": failed,
                "pass_rate": round(pass_rate, 4),
                "new_confidence": new_conf,
                "consolidation_id": consolidation_id,
            },
            run_id=run_id,
            session_id=env_id,
        )
        return ReplayGateResult(
            rule_id=rule_id,
            promoted=True,
            previous_status=prev_status,
            new_status="active",
            matched_transitions=matched,
            failed_transitions=failed,
            pass_rate=round(pass_rate, 4),
            reason=reason,
            evidence_ids=merged_evidence,
            consolidation_id=consolidation_id,
        )

    def get_active_rules(
        self,
        domain: str,
        *,
        min_confidence: float = 0.4,
        include_global: bool = True,
        regime_signature: str | None = None,
        technical_limits: list[str] | tuple[str, ...] | None = None,
        limit: int = 12,
    ) -> list[dict[str, Any]]:
        """Retrieve active rules for cross-session transfer scoped to the current regime."""
        clean_domain = domain.strip()
        domains = (
            [clean_domain, "global"]
            if include_global and clean_domain != "global"
            else [clean_domain]
        )
        target_regime = regime_signature or compute_regime_signature(technical_limits)
        regimes = (
            [target_regime, "global"]
            if include_global and target_regime != "global"
            else [target_regime]
        )
        safe_limit = max(1, min(int(limit), 200))

        domain_placeholders = ",".join("?" for _ in domains)
        regime_placeholders = ",".join("?" for _ in regimes)
        query = (
            "SELECT * FROM rules "
            f"WHERE domain IN ({domain_placeholders}) "
            f"AND regime_signature IN ({regime_placeholders}) "
            "AND status = 'active' AND confidence >= ? "
            "ORDER BY CASE WHEN regime_signature = ? THEN 0 ELSE 1 END, "
            "confidence DESC, success_count DESC, updated_at DESC "
            "LIMIT ?"
        )
        params: list[Any] = [
            *domains,
            *regimes,
            float(min_confidence),
            target_regime,
            safe_limit,
        ]
        with self.db.connection() as conn:
            rows = conn.execute(query, params).fetchall()
        return [dict(row) for row in rows]

    def format_brief_for_prompt(
        self,
        domain: str,
        *,
        max_rules: int = 8,
        regime_signature: str | None = None,
        technical_limits: list[str] | tuple[str, ...] | None = None,
    ) -> list[str]:
        rules = self.get_active_rules(
            domain,
            regime_signature=regime_signature,
            technical_limits=technical_limits,
            limit=max_rules,
        )
        return [
            f"[{r['rule_id']}|{r.get('regime_signature', 'global')}] "
            f"IF {r['condition_pattern']} -> {r['action_rule']} (conf={r['confidence']:.2f})"
            for r in rules
        ]

    def compact_context(
        self,
        raw_history: list[dict[str, Any]],
        *,
        domain: str,
        max_rules: int = 10,
        regime_signature: str | None = None,
        technical_limits: list[str] | tuple[str, ...] | None = None,
    ) -> CompactionResult:
        """Replace verbose multi-turn history with active symbolic rules."""
        target_regime = regime_signature or compute_regime_signature(technical_limits)
        rules = self.get_active_rules(
            domain,
            regime_signature=target_regime,
            technical_limits=technical_limits,
            limit=max_rules,
        )
        compact_rules = [
            {
                "id": r["rule_id"],
                "regime": r.get("regime_signature", "global"),
                "if": r["condition_pattern"],
                "do": r["action_rule"],
                "c": round(float(r["confidence"]), 2),
            }
            for r in rules
        ]
        compacted_payload = {
            "domain": domain,
            "regime_signature": target_regime,
            "turns_compacted": len(raw_history),
            "rules": compact_rules,
        }
        raw_serialized = json.dumps(raw_history, ensure_ascii=False, separators=(",", ":"))
        compacted_serialized = json.dumps(
            compacted_payload, ensure_ascii=False, separators=(",", ":")
        )
        raw_chars = len(raw_serialized)
        compacted_chars = len(compacted_serialized)
        ratio = 0.0 if raw_chars == 0 else max(0.0, 1.0 - (compacted_chars / raw_chars))
        return CompactionResult(
            domain=domain,
            regime_signature=target_regime,
            active_rules=rules,
            compacted_payload=compacted_payload,
            raw_chars=raw_chars,
            compacted_chars=compacted_chars,
            reduction_ratio=round(ratio, 4),
        )