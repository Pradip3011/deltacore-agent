"""Post-tool contradiction detector for active regime-scoped rules."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from app.memory.db import DeltaCoreDB, compute_regime_signature
from app.memory.state_graph import SymbolicStateGraph


@dataclass(frozen=True)
class ContradictionReport:
    domain: str
    regime_signature: str
    checked_rules: int
    quarantined_rule_ids: list[str]
    reasons: dict[str, str]


class PostToolContradictionHook:
    """Quarantines active rules when observed tool outputs contradict invariants."""

    def __init__(
        self,
        db: DeltaCoreDB,
        *,
        graph: SymbolicStateGraph | None = None,
        quarantine_on_failure: bool = True,
    ) -> None:
        self.db = db
        self.graph = graph or SymbolicStateGraph(db)
        self.quarantine_on_failure = quarantine_on_failure

    def evaluate_tool_result(
        self,
        *,
        domain: str,
        tool_name: str,
        result: dict[str, Any],
        technical_limits: list[str] | tuple[str, ...] | None = None,
        regime_signature: str | None = None,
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

        failed = bool(result.get("ok") is False or result.get("failed") is True)
        invariant_ok = bool(result.get("invariant_ok", True))
        violations = [
            str(v).strip()
            for v in (result.get("violations") or [])
            if str(v).strip()
        ]

        quarantined: list[str] = []
        reasons: dict[str, str] = {}
        ev_list = list(dict.fromkeys(evidence_ids or []))

        if failed or not invariant_ok or violations:
            for rule in active_rules:
                rule_id = str(rule["rule_id"])
                rule_regime = str(rule.get("regime_signature") or "global")
                action_text = str(rule.get("action_rule") or "").lower()

                # Only auto-quarantine regime-specific rules on drift; keep global rules
                # unless a violation explicitly names the rule or action.
                explicit_hit = rule_id.lower() in " ".join(violations).lower() or (
                    action_text and any(tok in " ".join(violations).lower() for tok in action_text.split()[:3])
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
                if self.db.quarantine_rule(
                    rule_id,
                    reason=reason,
                    evidence_ids=ev_list or [f"tool_drift:{tool_name}"],
                ):
                    quarantined.append(rule_id)
                    reasons[rule_id] = reason

            self.db.log_audit(
                "post_tool_contradiction_detected",
                {
                    "domain": domain,
                    "tool_name": tool_name,
                    "regime_signature": target_regime,
                    "quarantined_rule_ids": quarantined,
                    "violations": violations,
                },
                run_id=run_id,
                session_id=session_id,
            )

        return ContradictionReport(
            domain=domain,
            regime_signature=target_regime,
            checked_rules=len(active_rules),
            quarantined_rule_ids=quarantined,
            reasons=reasons,
        )