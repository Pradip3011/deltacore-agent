"""Post-tool contradiction detector for active regime-scoped rules."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from app.memory.db import DeltaCoreDB, compute_regime_signature
from app.memory.rule_revision import RuleRevisor
from app.memory.state_graph import SymbolicStateGraph


@dataclass(frozen=True)
class ContradictionReport:
    domain: str
    regime_signature: str
    checked_rules: int
    quarantined_rule_ids: list[str]
    reasons: dict[str, str]
    consolidation_id: str | None = None


class PostToolContradictionHook:
    """Quarantines active rules when observed tool outputs contradict invariants."""

    def __init__(
        self,
        db: DeltaCoreDB,
        *,
        graph: SymbolicStateGraph | None = None,
        revisor: RuleRevisor | None = None,
        quarantine_on_failure: bool = True,
        record_consolidation_on_quarantine: bool = True,
    ) -> None:
        self.db = db
        self.graph = graph or SymbolicStateGraph(db)
        self.revisor = revisor or RuleRevisor(db)
        self.quarantine_on_failure = quarantine_on_failure
        self.record_consolidation_on_quarantine = record_consolidation_on_quarantine

    @staticmethod
    def _has_explicit_violation_match(rule_id: str, action_text: str, violations_text: str) -> bool:
        if not violations_text:
            return False
        rid = rule_id.strip().lower()
        if rid and re.search(rf"(?<![a-z0-9_]){re.escape(rid)}(?![a-z0-9_])", violations_text):
            return True
        tokens = [
            tok
            for tok in re.findall(r"[a-z0-9_]{4,}", action_text.lower())
            if tok not in {"when", "then", "with", "from", "into", "rule", "using"}
        ]
        return any(tok in violations_text for tok in tokens[:4])

    def evaluate_tool_result(
        self,
        *,
        domain: str,
        tool_name: str,
        result: dict[str, Any],
        technical_limits: list[str] | tuple[str, ...] | None = None,
        regime_signature: str | None = None,
        anchor_regime_signature: str | None = None,
        run_id: str | None = None,
        session_id: str | None = None,
        evidence_ids: list[str] | None = None,
    ) -> ContradictionReport:
        target_regime = regime_signature or compute_regime_signature(technical_limits)
        active_rules = self.graph.get_active_rules(
            domain,
            regime_signature=target_regime,
            technical_limits=technical_limits,
            include_global=True,
        )

        # Deduplicate overlapping rules while preserving priority order.
        unique_rules: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        for rule in active_rules:
            rid = str(rule.get("rule_id") or "").strip()
            if not rid or rid in seen_ids:
                continue
            seen_ids.add(rid)
            unique_rules.append(rule)

        failed = bool(result.get("ok") is False or result.get("failed") is True)
        invariant_ok = bool(result.get("invariant_ok", True))
        raw_violations = result.get("violations")
        violations = (
            [str(v).strip() for v in raw_violations if str(v).strip()]
            if isinstance(raw_violations, list)
            else []
        )
        violations_text = " ".join(violations).lower()

        quarantined: list[str] = []
        reasons: dict[str, str] = {}
        ev_list = list(dict.fromkeys([e for e in (evidence_ids or []) if e]))
        if run_id:
            run_ev = f"run:{run_id}"
            if run_ev not in ev_list:
                ev_list.append(run_ev)

        if failed or not invariant_ok or violations:
            for rule in unique_rules:
                rule_id = str(rule["rule_id"])
                rule_regime = str(rule.get("regime_signature") or "global")
                action_text = str(rule.get("action_rule") or "")

                explicit_hit = self._has_explicit_violation_match(
                    rule_id,
                    action_text,
                    violations_text,
                )
                if not self.quarantine_on_failure:
                    continue
                if rule_regime == "global" and not explicit_hit:
                    continue

                reason = (
                    f"Post-tool contradiction on {tool_name}: "
                    f"failed={failed}, invariant_ok={invariant_ok}, "
                    f"violations={violations or ['unspecified_failure']}"
                )
                rev = self.revisor.quarantine_on_contradiction(
                    rule_id,
                    reason=reason,
                    run_id=run_id,
                    evidence_ids=ev_list or [f"tool_drift:{tool_name}"],
                )
                if rev.new_status in {"quarantined", "pruned"}:
                    quarantined.append(rule_id)
                    reasons[rule_id] = reason

            consolidation_id: str | None = None
            if quarantined and self.record_consolidation_on_quarantine:
                anchor = anchor_regime_signature or target_regime
                chain = [anchor] if anchor == target_regime else [anchor, target_regime]
                consolidation_id = self.db.record_consolidation_run(
                    domain=domain,
                    regime_chain=chain,
                    target_regime_signature=target_regime,
                    anchor_regime_signature=anchor,
                    retention_score=0.0,
                    ood_pass_rate_delta=-1.0,
                    transfer_delta=0.0,
                    quarantined_rules=quarantined,
                    rollback_count=0,
                    promoted=False,
                    status="quarantined_by_tool_contradiction",
                    run_id=run_id,
                    session_id=session_id,
                )

            self.db.log_audit(
                "post_tool_contradiction_detected",
                {
                    "domain": domain,
                    "tool_name": tool_name,
                    "regime_signature": target_regime,
                    "quarantined_rule_ids": quarantined,
                    "violations": violations,
                    "consolidation_id": consolidation_id,
                },
                run_id=run_id,
                session_id=session_id,
            )

            return ContradictionReport(
                domain=domain,
                regime_signature=target_regime,
                checked_rules=len(unique_rules),
                quarantined_rule_ids=quarantined,
                reasons=reasons,
                consolidation_id=consolidation_id,
            )

        return ContradictionReport(
            domain=domain,
            regime_signature=target_regime,
            checked_rules=len(unique_rules),
            quarantined_rule_ids=[],
            reasons={},
            consolidation_id=None,
        )