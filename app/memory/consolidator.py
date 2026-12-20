"""Consolidate repeated execution transitions into regime-scoped rules."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Any

from app.memory.db import DeltaCoreDB, SQLiteTransitionStore, compute_regime_signature
from app.memory.rule_revision import RuleRevisor


@dataclass(frozen=True)
class ConsolidationResult:
    promoted_rule_ids: list[str]
    skipped_groups: int
    total_transitions: int
    quarantined_rule_ids: list[str] = field(default_factory=list)
    consolidation_id: str | None = None


def _dedupe_preserve_order(items: list[str]) -> list[str]:
    return list(dict.fromkeys(item for item in items if item))


class TraceConsolidator:
    """Promotes repeated, consistent state transitions into candidate or gated rules."""

    def __init__(
        self,
        db: DeltaCoreDB,
        *,
        min_support: int = 3,
        default_confidence: float = 0.7,
        revisor: RuleRevisor | None = None,
    ) -> None:
        self.db = db
        self.min_support = max(1, int(min_support))
        self.default_confidence = float(default_confidence)
        self.revisor = revisor or RuleRevisor(db)

    def consolidate_env(
        self,
        *,
        env_id: str,
        domain: str,
        condition_pattern: str = "repeated_verified_transition",
        status: str = "candidate",
        evidence_prefix: str = "trace",
        anchor_regime_signature: str | None = None,
        regime_chain: list[str] | None = None,
        retention_score: float | None = None,
        ood_pass_rate_delta: float | None = None,
        transfer_delta: float = 0.0,
        run_id: str | None = None,
    ) -> ConsolidationResult:
        clean_env_id = env_id.strip()
        clean_domain = domain.strip()
        if not clean_env_id:
            raise ValueError("env_id must be a non-empty string.")
        if not clean_domain:
            raise ValueError("domain must be a non-empty string.")

        use_retention_gate = retention_score is not None and ood_pass_rate_delta is not None
        gate_retention = 0.0
        gate_ood_delta = 0.0
        if use_retention_gate:
            gate_retention = float(retention_score)
            gate_ood_delta = float(ood_pass_rate_delta)
            if not (math.isfinite(gate_retention) and math.isfinite(gate_ood_delta)):
                raise ValueError("retention_score and ood_pass_rate_delta must be finite numbers.")

        store = SQLiteTransitionStore(self.db, env_id=clean_env_id)
        transitions = store.get_all_transitions()
        if not transitions:
            return ConsolidationResult([], 0, 0, [])

        buckets: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for idx, item in enumerate(transitions):
            state = item.get("state") or {}
            action = str(item.get("action") or "").strip()
            if not action:
                continue
            limits = state.get("technical_limits") if isinstance(state, dict) else None
            regime = compute_regime_signature(limits if isinstance(limits, list) else None)
            next_state = item.get("next_state") if isinstance(item.get("next_state"), dict) else {}
            buckets.setdefault((regime, action), []).append(
                {
                    "step": idx,
                    "next_state": next_state,
                }
            )

        promoted: list[str] = []
        quarantined: list[str] = []
        skipped = 0
        regimes_seen: list[str] = []

        for (regime, action), entries in buckets.items():
            if regime not in regimes_seen:
                regimes_seen.append(regime)

            if len(entries) < self.min_support:
                skipped += 1
                continue

            has_failures = any(bool((e.get("next_state") or {}).get("failed")) for e in entries)
            has_successes = any(not bool((e.get("next_state") or {}).get("failed")) for e in entries)

            digest = hashlib.sha256(
                json.dumps(
                    {"domain": clean_domain, "regime": regime, "action": action},
                    sort_keys=True,
                ).encode("utf-8")
            ).hexdigest()[:12]
            rule_id = f"auto-{clean_domain}-{digest}"
            evidence_ids = [f"{evidence_prefix}:{clean_env_id}:{e['step']}" for e in entries]

            if has_failures and has_successes:
                self.db.upsert_regime_rule(
                    rule_id=rule_id,
                    domain=clean_domain,
                    condition_pattern=condition_pattern,
                    action_rule=action,
                    regime_signature=regime,
                    confidence=self.default_confidence,
                    status="candidate",
                    source_session_id=clean_env_id,
                    evidence_ids=evidence_ids,
                )
                self.revisor.quarantine_on_contradiction(
                    rule_id,
                    reason="conflicting_transition_outcomes_in_replay_bucket",
                    run_id=run_id,
                    evidence_ids=evidence_ids,
                )
                quarantined.append(rule_id)
                skipped += 1
                continue

            if has_failures:
                skipped += 1
                continue

            initial_status = "candidate" if use_retention_gate else status
            self.db.upsert_regime_rule(
                rule_id=rule_id,
                domain=clean_domain,
                condition_pattern=condition_pattern,
                action_rule=action,
                regime_signature=regime,
                confidence=self.default_confidence,
                status=initial_status,
                source_session_id=clean_env_id,
                evidence_ids=evidence_ids,
            )

            if use_retention_gate:
                anchor = anchor_regime_signature or (regimes_seen[0] if regimes_seen else regime)
                chain = _dedupe_preserve_order(regime_chain or [*regimes_seen])
                rev = self.revisor.promote_with_retention_gate(
                    rule_id,
                    regime_chain=chain,
                    anchor_regime_signature=anchor,
                    target_regime_signature=regime,
                    retention_score=gate_retention,
                    ood_pass_rate_delta=gate_ood_delta,
                    transfer_delta=transfer_delta,
                    promoted_confidence=self.default_confidence,
                    reason="trace_consolidation_retention_gate",
                    run_id=run_id,
                    session_id=clean_env_id,
                    evidence_ids=evidence_ids,
                )
                if rev.promoted:
                    promoted.append(rule_id)
                else:
                    quarantined.append(rule_id)
            else:
                promoted.append(rule_id)

        consolidation_id: str | None = None
        if use_retention_gate and regimes_seen:
            target_reg = regimes_seen[-1]
            anchor_reg = anchor_regime_signature or regimes_seen[0]
            chain = _dedupe_preserve_order(regime_chain or [*regimes_seen])
            consolidation_id = self.db.record_consolidation_run(
                domain=clean_domain,
                regime_chain=chain,
                target_regime_signature=target_reg,
                anchor_regime_signature=anchor_reg,
                retention_score=gate_retention,
                ood_pass_rate_delta=gate_ood_delta,
                transfer_delta=transfer_delta,
                quarantined_rules=quarantined,
                rollback_count=0,
                promoted=bool(promoted) and not quarantined,
                status="consolidated_with_gate",
                run_id=run_id,
                session_id=clean_env_id,
            )

        self.db.log_audit(
            "trace_consolidation_completed",
            {
                "env_id": clean_env_id,
                "domain": clean_domain,
                "promoted_rule_ids": promoted,
                "quarantined_rule_ids": quarantined,
                "skipped_groups": skipped,
                "total_transitions": len(transitions),
                "consolidation_id": consolidation_id,
            },
            run_id=run_id,
            session_id=clean_env_id,
        )
        return ConsolidationResult(
            promoted_rule_ids=promoted,
            skipped_groups=skipped,
            total_transitions=len(transitions),
            quarantined_rule_ids=quarantined,
            consolidation_id=consolidation_id,
        )