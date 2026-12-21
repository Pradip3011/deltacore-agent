
"""
=============================================================
DeltaCore Agent - Selective Contradiction Attribution Engine

File    : app/memory/contradiction_hook.py
Version : 2.0

Responsibilities
----------------
- Detect post-tool contradictions
- Attribute failures to affected rules
- Preserve unrelated active knowledge
- Quarantine explicitly contradicted rules
- Discover novel failure patterns
- Deduplicate quarantined drafts
- Maintain regime isolation
- Record auditable governance decisions

Design Principles
-----------------
- Failure does not imply rule contradiction
- No blanket regime-wide quarantine
- No single-token contradiction attribution
- Explicit attribution before rule demotion
- Preserve deterministic draft identifiers
- Preserve existing public interfaces
=============================================================
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time

from dataclasses import dataclass, field
from typing import Any

from app.memory.db import (
    DeltaCoreDB,
    compute_regime_signature,
)

from app.memory.rule_revision import RuleRevisor
from app.memory.state_graph import SymbolicStateGraph


logger = logging.getLogger(__name__)


# ==========================================================
# Contradiction Report
# ==========================================================

@dataclass(frozen=True)
class ContradictionReport:

    domain: str

    regime_signature: str

    checked_rules: int

    quarantined_rule_ids: list[str]

    reasons: dict[str, str]

    consolidation_id: str | None = None

    # Additional backward-compatible telemetry

    preserved_rule_ids: list[str] = field(
        default_factory=list
    )

    contradicted_rule_ids: list[str] = field(
        default_factory=list
    )

    novel_draft_ids: list[str] = field(
        default_factory=list
    )

    attribution_reasons: dict[str, str] = field(
        default_factory=dict
    )

    decision: str = "NO_CONTRADICTION"

    elapsed_ms: float = 0.0


# ==========================================================
# Contradiction Hook
# ==========================================================

class PostToolContradictionHook:

    """
    Evaluates tool failures against active regime-scoped
    and global knowledge.

    Existing rules are quarantined only when the tool
    result contains explicit rule-level contradiction
    attribution.

    Unattributed failures are retained as quarantined
    drafts without invalidating unrelated knowledge.
    """

    def __init__(
        self,
        db: DeltaCoreDB,
        *,
        graph: SymbolicStateGraph | None = None,
        revisor: RuleRevisor | None = None,
        quarantine_on_failure: bool = True,
        record_consolidation_on_quarantine: bool = True,
        mint_draft_on_novel_failure: bool = True,
    ) -> None:

        self.db = db

        self.graph = (
            graph
            or SymbolicStateGraph(db)
        )

        self.revisor = (
            revisor
            or RuleRevisor(db)
        )

        self.quarantine_on_failure = (
            quarantine_on_failure
        )

        self.record_consolidation_on_quarantine = (
            record_consolidation_on_quarantine
        )

        self.mint_draft_on_novel_failure = (
            mint_draft_on_novel_failure
        )

    # ======================================================
    # Utility Methods
    # ======================================================

    @staticmethod
    def _elapsed_ms(
        started: float,
    ) -> float:

        return round(
            (time.perf_counter() - started) * 1000,
            3,
        )

    @staticmethod
    def _unique_strings(
        values: Any,
    ) -> list[str]:

        if not isinstance(
            values,
            (list, tuple, set),
        ):
            return []

        return list(
            dict.fromkeys(
                str(value).strip()
                for value in values
                if value is not None
                and str(value).strip()
            )
        )

    @staticmethod
    def _extract_violations(
        result: dict[str, Any],
    ) -> list[str]:

        raw = result.get("violations")

        if isinstance(raw, str):

            return (
                [raw.strip()]
                if raw.strip()
                else []
            )

        if not isinstance(raw, (list, tuple)):
            return []

        violations: list[str] = []

        for item in raw:

            if isinstance(item, dict):

                message = (
                    item.get("message")
                    or item.get("reason")
                    or item.get("code")
                )

                if message:

                    violations.append(
                        str(message).strip()
                    )

                else:

                    violations.append(
                        json.dumps(
                            item,
                            sort_keys=True,
                            default=str,
                        )
                    )

            elif item is not None:

                value = str(item).strip()

                if value:
                    violations.append(value)

        return list(
            dict.fromkeys(violations)
        )

    # ======================================================
    # Explicit Rule Attribution
    # ======================================================

    @staticmethod
    def _extract_contradicted_rule_ids(
        result: dict[str, Any],
    ) -> set[str]:

        """
        Extract explicit contradiction attribution.

        Merely applying a rule does not prove that
        the rule caused the failure.

        Only fields specifically identifying contradicted
        or violated rules are accepted.
        """

        attributed: set[str] = set()

        explicit_fields = (
            "contradicted_rule_ids",
            "violated_rule_ids",
            "failed_rule_ids",
        )

        for key in explicit_fields:

            value = result.get(key)

            if isinstance(value, str):

                if value.strip():
                    attributed.add(value.strip())

            elif isinstance(value, (list, tuple, set)):

                for item in value:

                    if isinstance(item, str):

                        if item.strip():
                            attributed.add(item.strip())

        # Structured rule-level violations.

        raw_violations = result.get("violations")

        if isinstance(raw_violations, (list, tuple)):

            for violation in raw_violations:

                if not isinstance(violation, dict):
                    continue

                rule_id = violation.get("rule_id")

                if not isinstance(rule_id, str):
                    continue

                if not rule_id.strip():
                    continue

                contradicted = (
                    violation.get("contradicted") is True
                    or violation.get("invariant_ok") is False
                    or violation.get("violated") is True
                )

                if contradicted:

                    attributed.add(
                        rule_id.strip()
                    )

        return attributed

    # ======================================================
    # Strict Violation Matching
    # ======================================================

    @staticmethod
    def _has_explicit_violation_match(
        rule_id: str,
        action_text: str,
        violations_text: str,
    ) -> bool:

        """
        Match a complete rule identifier.

        action_text remains in the method signature for
        backward compatibility, but action-token overlap
        is deliberately not used as contradiction evidence.
        """

        del action_text

        if not violations_text:
            return False

        rid = rule_id.strip()

        if not rid:
            return False

        pattern = (
            rf"(?<![a-zA-Z0-9_-])"
            rf"{re.escape(rid)}"
            rf"(?![a-zA-Z0-9_-])"
        )

        return bool(
            re.search(
                pattern,
                violations_text,
                flags=re.IGNORECASE,
            )
        )

    # ======================================================
    # Attribution Decision
    # ======================================================

    def _attribute_contradiction(
        self,
        *,
        rule: dict[str, Any],
        result: dict[str, Any],
        violations_text: str,
        explicit_rule_ids: set[str],
        target_regime: str,
    ) -> tuple[bool, str]:

        rule_id = str(
            rule.get("rule_id") or ""
        ).strip()

        rule_regime = str(
            rule.get("regime_signature")
            or "global"
        )

        if not rule_id:

            return False, "INVALID_RULE_ID"

        # Never revise a rule belonging to an
        # unrelated regime.

        if rule_regime not in {
            target_regime,
            "global",
        }:

            return False, "REGIME_MISMATCH"

        if rule_id in explicit_rule_ids:

            return True, "EXPLICIT_RULE_ATTRIBUTION"

        explicit_hit = (
            self._has_explicit_violation_match(
                rule_id,
                str(rule.get("action_rule") or ""),
                violations_text,
            )
        )

        if explicit_hit:

            return True, "EXPLICIT_RULE_ID_IN_VIOLATION"

        # Optional structured contradiction object.

        contradiction = result.get(
            "contradiction"
        )

        if isinstance(contradiction, dict):

            contradiction_rule = str(
                contradiction.get("rule_id") or ""
            ).strip()

            confirmed = (
                contradiction.get("confirmed") is True
                or contradiction.get("violated") is True
                or contradiction.get("invariant_ok") is False
            )

            if (
                contradiction_rule == rule_id
                and confirmed
            ):

                return True, (
                    "STRUCTURED_CONTRADICTION_CONFIRMED"
                )

        # Failures without explicit attribution must
        # not invalidate existing active knowledge.

        return False, "NO_EXPLICIT_CONTRADICTION"

    # ======================================================
    # Deterministic Draft Identity
    # ======================================================

    @staticmethod
    def _draft_rule_id(
        *,
        domain: str,
        regime_signature: str,
        tool_name: str,
        violations: list[str],
    ) -> str:

        # Preserve the original hashing algorithm.
        # Existing novelty-discovery identifiers
        # remain compatible.

        digest = hashlib.sha256(
            json.dumps(
                {
                    "domain": domain,
                    "regime_signature": regime_signature,
                    "tool_name": tool_name,
                    "violations": sorted(
                        set(violations)
                    ),
                },
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()[:12]

        return f"draft-{domain}-{digest}"

    # ======================================================
    # Evidence Provenance
    # ======================================================

    def _build_evidence_ids(
        self,
        *,
        evidence_ids: list[str] | None,
        run_id: str | None,
        tool_name: str,
    ) -> list[str]:

        evidence = self._unique_strings(
            evidence_ids or []
        )

        if run_id:

            run_evidence = f"run:{run_id}"

            if run_evidence not in evidence:

                evidence.append(
                    run_evidence
                )

        return evidence or [
            f"tool_drift:{tool_name}"
        ]

    # ======================================================
    # Active Rule Retrieval
    # ======================================================

    def _get_unique_active_rules(
        self,
        *,
        domain: str,
        target_regime: str,
        technical_limits: list[str] | tuple[str, ...] | None,
    ) -> list[dict[str, Any]]:

        active_rules = self.graph.get_active_rules(
            domain,
            regime_signature=target_regime,
            technical_limits=technical_limits,
            include_global=True,
        )

        unique_rules: list[dict[str, Any]] = []

        seen_ids: set[str] = set()

        for rule in active_rules:

            rule_id = str(
                rule.get("rule_id") or ""
            ).strip()

            if not rule_id:
                continue

            if rule_id in seen_ids:
                continue

            seen_ids.add(rule_id)

            unique_rules.append(rule)

        return unique_rules

    # ======================================================
    # Novel Failure Discovery
    # ======================================================

    def _mint_novel_draft(
        self,
        *,
        domain: str,
        target_regime: str,
        tool_name: str,
        violations: list[str],
        failed: bool,
        invariant_ok: bool,
        evidence_ids: list[str],
        run_id: str | None,
        session_id: str | None,
    ) -> tuple[str, str]:

        draft_id = self._draft_rule_id(
            domain=domain,
            regime_signature=target_regime,
            tool_name=tool_name,
            violations=violations,
        )

        reason = (
            f"Novel or unattributed failure on "
            f"{tool_name}: "
            f"failed={failed}, "
            f"invariant_ok={invariant_ok}, "
            f"violations="
            f"{violations or ['unspecified_failure']}"
        )

        self.db.upsert_regime_rule(
            rule_id=draft_id,
            domain=domain,
            condition_pattern=(
                "novel_failure_quarantine"
            ),
            action_rule=json.dumps(
                {
                    "type": (
                        "quarantine_until_holdout"
                    ),
                    "tool_name": tool_name,
                    "violations": violations,
                }
            ),
            regime_signature=target_regime,
            confidence=0.0,
            status="quarantined",
            source_session_id=(
                session_id
                or run_id
                or "contradiction_hook"
            ),
            evidence_ids=evidence_ids,
        )

        return draft_id, reason

    # ======================================================
    # Consolidation Audit
    # ======================================================

    def _record_quarantine(
        self,
        *,
        domain: str,
        target_regime: str,
        anchor_regime_signature: str | None,
        quarantined: list[str],
        run_id: str | None,
        session_id: str | None,
    ) -> str | None:

        if not quarantined:
            return None

        if not self.record_consolidation_on_quarantine:
            return None

        anchor = (
            anchor_regime_signature
            or target_regime
        )

        chain = (
            [anchor]
            if anchor == target_regime
            else [anchor, target_regime]
        )

        return self.db.record_consolidation_run(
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
            status=(
                "quarantined_by_tool_contradiction"
            ),
            run_id=run_id,
            session_id=session_id,
        )

    # ======================================================
    # Main Evaluation Entry Point
    # ======================================================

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

        started = time.perf_counter()

        if not isinstance(result, dict):

            raise ValueError(
                "Tool result must be a dictionary."
            )

        target_regime = (
            regime_signature
            or compute_regime_signature(
                technical_limits
            )
        )

        unique_rules = (
            self._get_unique_active_rules(
                domain=domain,
                target_regime=target_regime,
                technical_limits=technical_limits,
            )
        )

        failed = (
            result.get("ok") is False
            or result.get("failed") is True
        )

        invariant_ok = bool(
            result.get("invariant_ok", True)
        )

        violations = self._extract_violations(
            result
        )

        violations_text = " ".join(
            violations
        )

        explicit_rule_ids = (
            self._extract_contradicted_rule_ids(
                result
            )
        )

        # Explicit IDs must not be lost to the normal prompt retrieval limit.
        structured = result.get("contradiction")
        if isinstance(structured, dict) and isinstance(structured.get("rule_id"), str) and any((structured.get("confirmed") is True, structured.get("violated") is True, structured.get("invariant_ok") is False)):
            explicit_rule_ids.add(structured["rule_id"].strip())
        seen = {r["rule_id"] for r in unique_rules}
        for rid in sorted(explicit_rule_ids - seen):
            row = self.graph.get_rule(rid)
            if row and row["domain"] in {domain, "global"} and row["regime_signature"] in {target_regime, "global"} and row["status"] in {"active", "archived", "downgraded", "candidate"}:
                unique_rules.append(row)

        failure_detected = bool(
            failed
            or not invariant_ok
            or violations
            or explicit_rule_ids
        )

        quarantined: list[str] = []

        contradicted: list[str] = []

        preserved: list[str] = []

        novel_drafts: list[str] = []

        reasons: dict[str, str] = {}

        attribution_reasons: dict[str, str] = {}

        consolidation_id: str | None = None

        # ==================================================
        # Stage 1: Successful Tool Execution
        # ==================================================

        if not failure_detected:

            return ContradictionReport(
                domain=domain,
                regime_signature=target_regime,
                checked_rules=len(unique_rules),
                quarantined_rule_ids=[],
                reasons={},
                consolidation_id=None,
                preserved_rule_ids=[
                    str(rule["rule_id"])
                    for rule in unique_rules
                ],
                decision="NO_CONTRADICTION",
                elapsed_ms=self._elapsed_ms(
                    started
                ),
            )

        # ==================================================
        # Stage 2: Evidence Provenance
        # ==================================================

        evidence = self._build_evidence_ids(
            evidence_ids=evidence_ids,
            run_id=run_id,
            tool_name=tool_name,
        )

        # ==================================================
        # Stage 3: Selective Contradiction Attribution
        # ==================================================

        for rule in unique_rules:

            rule_id = str(
                rule["rule_id"]
            )

            is_contradicted, attribution = (
                self._attribute_contradiction(
                    rule=rule,
                    result=result,
                    violations_text=violations_text,
                    explicit_rule_ids=explicit_rule_ids,
                    target_regime=target_regime,
                )
            )

            attribution_reasons[rule_id] = (
                attribution
            )

            if not is_contradicted:

                preserved.append(rule_id)

                continue

            contradicted.append(rule_id)

            if not self.quarantine_on_failure:

                preserved.append(rule_id)

                continue

            reason = (
                f"Post-tool contradiction on "
                f"{tool_name}: "
                f"attribution={attribution}, "
                f"failed={failed}, "
                f"invariant_ok={invariant_ok}, "
                f"violations="
                f"{violations or ['unspecified_failure']}"
            )

            revision = (
                self.revisor.quarantine_on_contradiction(
                    rule_id,
                    reason=reason,
                    run_id=run_id,
                    evidence_ids=evidence,
                )
            )

            if revision.new_status in {
                "quarantined",
                "pruned",
            }:

                quarantined.append(rule_id)

                reasons[rule_id] = reason

            else:

                attribution_reasons[rule_id] = (
                    f"{attribution}:"
                    f"REVISION_STATUS_"
                    f"{revision.new_status}"
                )

                logger.warning(
                    "Contradicted rule was not "
                    "quarantined | rule=%s | status=%s",
                    rule_id,
                    revision.new_status,
                )

        # ==================================================
        # Stage 4: Novel or Unattributed Failure
        # ==================================================

        if (
            self.quarantine_on_failure
            and self.mint_draft_on_novel_failure
            and not contradicted
        ):

            draft_id, reason = (
                self._mint_novel_draft(
                    domain=domain,
                    target_regime=target_regime,
                    tool_name=tool_name,
                    violations=violations,
                    failed=failed,
                    invariant_ok=invariant_ok,
                    evidence_ids=evidence,
                    run_id=run_id,
                    session_id=session_id,
                )
            )

            quarantined.append(draft_id)

            novel_drafts.append(draft_id)

            reasons[draft_id] = reason

            attribution_reasons[draft_id] = (
                "NOVEL_OR_UNATTRIBUTED_FAILURE"
            )

        # ==================================================
        # Stage 5: Governance Decision
        # ==================================================

        if not self.quarantine_on_failure:

            decision = "QUARANTINE_DISABLED"

        elif contradicted and quarantined:

            decision = (
                "SELECTIVE_RULE_QUARANTINE"
            )

        elif contradicted:

            decision = (
                "CONTRADICTION_REVISION_UNRESOLVED"
            )

        elif novel_drafts:

            decision = (
                "NOVEL_FAILURE_QUARANTINED"
            )

        else:

            decision = (
                "UNATTRIBUTED_FAILURE"
            )

        # ==================================================
        # Stage 6: Consolidation Audit
        # ==================================================

        consolidation_id = (
            self._record_quarantine(
                domain=domain,
                target_regime=target_regime,
                anchor_regime_signature=(
                    anchor_regime_signature
                ),
                quarantined=quarantined,
                run_id=run_id,
                session_id=session_id,
            )
        )

        # ==================================================
        # Stage 7: Structured Audit Trail
        # ==================================================

        self.db.log_audit(
            "post_tool_contradiction_detected",
            {
                "domain": domain,
                "tool_name": tool_name,
                "regime_signature": target_regime,
                "decision": decision,
                "failed": failed,
                "invariant_ok": invariant_ok,
                "checked_rules": len(unique_rules),
                "quarantined_rule_ids": quarantined,
                "contradicted_rule_ids": contradicted,
                "preserved_rule_ids": preserved,
                "novel_draft_ids": novel_drafts,
                "explicit_rule_ids": sorted(
                    explicit_rule_ids
                ),
                "attribution_reasons": (
                    attribution_reasons
                ),
                "violations": violations,
                "consolidation_id": consolidation_id,
                "elapsed_ms": self._elapsed_ms(
                    started
                ),
            },
            run_id=run_id,
            session_id=session_id,
        )

        # ==================================================
        # Stage 8: Final Contradiction Report
        # ==================================================

        report = ContradictionReport(
            domain=domain,
            regime_signature=target_regime,
            checked_rules=len(unique_rules),
            quarantined_rule_ids=quarantined,
            reasons=reasons,
            consolidation_id=consolidation_id,
            preserved_rule_ids=preserved,
            contradicted_rule_ids=contradicted,
            novel_draft_ids=novel_drafts,
            attribution_reasons=attribution_reasons,
            decision=decision,
            elapsed_ms=self._elapsed_ms(
                started
            ),
        )

        logger.info(
            "Contradiction evaluation | "
            "domain=%s | regime=%s | tool=%s | "
            "decision=%s | checked=%d | "
            "preserved=%d | contradicted=%d | "
            "quarantined=%d | drafts=%d | "
            "elapsed_ms=%.3f",
            report.domain,
            report.regime_signature,
            tool_name,
            report.decision,
            report.checked_rules,
            len(report.preserved_rule_ids),
            len(report.contradicted_rule_ids),
            len(report.quarantined_rule_ids),
            len(report.novel_draft_ids),
            report.elapsed_ms,
        )

        return report
