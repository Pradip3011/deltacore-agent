"""DeltaCore V3: governed symbolic memory and independent holdout validation."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

from app.memory.db import DeltaCoreDB, compute_regime_signature, utc_now_iso, flat_rule_snapshot


def _canonical_action_key(action_text: str) -> str:
    """Compare complete actions, preserving case and JSON parameter values."""
    cleaned = (action_text or "").strip()
    if not cleaned:
        return ""
    try:
        parsed = json.loads(cleaned)
        return "json:" + json.dumps(parsed, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (ValueError, TypeError):
        return "text:" + cleaned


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
    """Compact symbolic representation and measured character-level reduction ratio."""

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
    unknown_transitions: int = 0
    excluded_transitions: int = 0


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
        domain, condition_pattern, action_rule = (self.db.scrub_text(x.strip()) for x in (domain, condition_pattern, action_rule))
        regime_signature = self.db.scrub_text((regime_signature or "global").strip())
        if not all((domain, condition_pattern, action_rule, regime_signature)):
            raise ValueError("Rule identity must not be empty")
        with self.db.connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            old = conn.execute("SELECT * FROM rules WHERE rule_id=?", (rid,)).fetchone()
            if old is not None:
                if tuple(old[k] for k in ("domain", "condition_pattern", "action_rule", "regime_signature")) != (domain, condition_pattern, action_rule, regime_signature):
                    raise ValueError("Existing rule identity cannot be changed")
                return rid
            now = utc_now_iso()
            # Explicit trusted registration remains available for legacy seed rules.
            conn.execute("""INSERT INTO rules(rule_id,domain,condition_pattern,action_rule,
                confidence,status,source_session_id,regime_signature,evidence_ids_json,created_at,updated_at)
                VALUES(?,?,?,?,?,'active',?,?,?,?,?)""", (rid, domain, condition_pattern, action_rule,
                confidence, source_session_id, regime_signature, self.db.scrub_and_dump(_dedupe_preserve_order(evidence_ids or [])), now, now))
            conn.execute("INSERT INTO audit_logs(event_type,session_id,payload_json,created_at) VALUES(?,?,?,?)",
                ("rule_recorded", source_session_id, self.db.scrub_and_dump({"rule_id":rid,"domain":domain,"regime_signature":regime_signature,"confidence":confidence,"trusted_registration":True}), now))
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
        source_run_id: str | None = None,
    ) -> ReplayGateResult:
        """Validate explicitly labelled, post-discovery holdout observations.

        Holdout state must contain evidence_role='holdout' and source_run_id.
        Use a separate holdout environment to avoid consolidation consuming it.
        """
        from datetime import datetime
        def metric(value, low, high):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not low <= value <= high:
                raise ValueError("Invalid replay metric")
            return float(value)
        min_pass_rate = metric(min_pass_rate, 0, 1)
        min_retention_score = metric(min_retention_score, 0, 1)
        min_ood_delta = metric(min_ood_delta, -1, 1)
        if isinstance(min_support, bool) or not isinstance(min_support, int) or min_support < 1:
            raise ValueError("min_support must be a positive integer")
        if (retention_score is None) != (ood_pass_rate_delta is None):
            raise ValueError("Both retention metrics are required")
        gated = retention_score is not None
        if gated:
            retention_score = metric(retention_score, 0, 1)
            ood_pass_rate_delta = metric(ood_pass_rate_delta, -1, 1)
        if promoted_confidence is not None:
            promoted_confidence = metric(promoted_confidence, 0, 1)
        with self.db.connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT * FROM rules WHERE rule_id=?", (rule_id,)).fetchone()
            if row is None:
                raise ValueError(f"Rule not found: {rule_id!r}")
            rule = dict(row)
            prev = rule["status"]
            if prev != "candidate":
                return ReplayGateResult(rule_id, False, prev, prev, 0, 0, 0., "NOT_CANDIDATE", [])
            regime = rule["regime_signature"]
            key = _canonical_action_key(rule["action_rule"])
            existing = _parse_evidence_ids(rule["evidence_ids_json"])
            discovery_ids = set()
            discovery_runs = set()
            # The ledger is authoritative for consolidated candidates. Do not
            # infer discovery provenance from ambiguous positional evidence IDs.
            ledger_exists = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='consolidation_evidence_v3'").fetchone()
            provenance_complete = bool(ledger_exists)
            if ledger_exists:
                rows = conn.execute("""SELECT e.transition_id, t.state_json, t.env_id AS actual_env,
                    e.env_id AS ledger_env FROM consolidation_evidence_v3 e
                    LEFT JOIN state_transitions t ON t.id=e.transition_id
                    WHERE e.domain=? AND e.regime=? AND e.action=?""",
                    (rule["domain"], regime, rule["action_rule"])).fetchall()
                for tx in rows:
                    discovery_ids.add(tx["transition_id"])
                    st = json.loads(tx["state_json"]) if tx["state_json"] else None
                    source = st.get("source_run_id") if isinstance(st, dict) else None
                    if (not isinstance(source, str) or not source.strip()
                            or tx["actual_env"] != tx["ledger_env"]):
                        provenance_complete = False
                    else:
                        discovery_runs.add(source.strip())
            expected_source = source_run_id.strip() if isinstance(source_run_id, str) else ""
            provenance_complete = (provenance_complete and bool(discovery_ids)
                                   and bool(discovery_runs))
            source_eligible = (bool(expected_source) and expected_source not in discovery_runs
                               and isinstance(run_id, str) and bool(run_id.strip())
                               and expected_source != run_id.strip()
                               and env_id != rule["source_session_id"])
            matched = failed = unknown = excluded = 0
            evidence = []
            # A holdout must be collected after candidate creation. This also
            # excludes historical evidence not explicitly listed on the rule.
            created = datetime.fromisoformat(rule["created_at"])
            for tx in conn.execute("SELECT id,state_json,action,next_state_json,created_at FROM state_transitions WHERE env_id=? ORDER BY id", (env_id,)):
                state = json.loads(tx["state_json"])
                if not isinstance(state, dict):
                    continue
                limits = state.get("technical_limits")
                if compute_regime_signature(limits if isinstance(limits, list) else None) != regime or _canonical_action_key(tx["action"]) != key:
                    continue
                source = state.get("source_run_id")
                if (tx["id"] in discovery_ids or datetime.fromisoformat(tx["created_at"]) <= created
                        or state.get("evidence_role") != "holdout" or not isinstance(source, str)
                        or source.strip() != expected_source or not provenance_complete or not source_eligible):
                    excluded += 1
                    continue
                outcome = json.loads(tx["next_state_json"])
                matched += 1
                if isinstance(outcome, dict) and (outcome.get("failed") is True or outcome.get("ok") is False or outcome.get("invariant_ok") is False or outcome.get("violations")):
                    failed += 1
                    label = "fail"
                elif isinstance(outcome, dict) and (outcome.get("ok") is True or outcome.get("failed") is False):
                    label = "ok"
                else:
                    unknown += 1
                    label = "unknown"
                evidence.append(f"replay_{label}:id:{tx['id']}")
            rate = (matched-failed-unknown)/matched if matched else 0.
            retention_ok = not gated or (retention_score >= min_retention_score and ood_pass_rate_delta >= min_ood_delta)
            passed = matched >= min_support and failed == 0 and unknown == 0 and rate >= min_pass_rate and retention_ok
            reason = ("PROMOTED_INDEPENDENT_HOLDOUT" if passed else "HOLDOUT_FAILURE" if failed else "UNKNOWN_HOLDOUT_OUTCOME" if unknown else "INSUFFICIENT_INDEPENDENT_HOLDOUT" if matched < min_support else "RETENTION_GATE_REJECTED")
            now = utc_now_iso()
            cid = None
            merged = _dedupe_preserve_order(existing + evidence)
            if passed:
                updated = conn.execute("""UPDATE rules SET status='active',confidence=?,evidence_ids_json=?,
                    rollback_snapshot_json=?,quarantine_reason=NULL,updated_at=? WHERE rule_id=? AND status='candidate'""",
                    (promoted_confidence if promoted_confidence is not None else rule["confidence"], self.db.scrub_and_dump(merged), flat_rule_snapshot(row), now, rule_id))
                if updated.rowcount != 1:
                    raise RuntimeError("Candidate changed during promotion")
            if gated:
                cid = str(uuid4())
                anchor = anchor_regime_signature or regime
                chain = _dedupe_preserve_order(regime_chain or [anchor, regime])
                conn.execute("""INSERT INTO consolidation_runs(consolidation_id,domain,regime_chain_json,target_regime_signature,
                    anchor_regime_signature,retention_score,ood_pass_rate_delta,transfer_delta,quarantined_rules_json,
                    rollback_count,promoted,status,run_id,session_id,created_at) VALUES(?,?,?,?,?,?,?,?,?,0,?,?,?,?,?)""",
                    (cid,rule["domain"],self.db.scrub_and_dump(chain),regime,anchor,retention_score,ood_pass_rate_delta,
                    round(rate-min_pass_rate,4),"[]",int(passed),"promoted_after_replay" if passed else "replay_retention_rejected",run_id,env_id,now))
                conn.execute("INSERT INTO audit_logs(event_type,run_id,session_id,payload_json,created_at) VALUES(?,?,?,?,?)",
                    ("consolidation_recorded",run_id,env_id,self.db.scrub_and_dump({"consolidation_id":cid,"promoted":passed}),now))
            conn.execute("INSERT INTO audit_logs(event_type,run_id,session_id,payload_json,created_at) VALUES(?,?,?,?,?)",
                ("candidate_promoted_after_replay" if passed else "candidate_replay_rejected",run_id,env_id,
                self.db.scrub_and_dump({"rule_id":rule_id,"env_id":env_id,"matched_transitions":matched,"failed_transitions":failed,
                "unknown_transitions":unknown,"excluded_transitions":excluded,"expected_source_run_id":expected_source,"discovery_runs":sorted(discovery_runs),"provenance_complete":provenance_complete,"pass_rate":rate,"reason":reason,"consolidation_id":cid}),now))
            return ReplayGateResult(rule_id,passed,prev,"active" if passed else prev,matched,failed,round(rate,4),reason,
                merged if passed else evidence,cid,unknown,excluded)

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