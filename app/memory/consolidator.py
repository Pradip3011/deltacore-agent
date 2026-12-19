"""Consolidate repeated execution transitions into regime-scoped candidate rules."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

from app.memory.db import DeltaCoreDB, SQLiteTransitionStore, compute_regime_signature


@dataclass(frozen=True)
class ConsolidationResult:
    promoted_rule_ids: list[str]
    skipped_groups: int
    total_transitions: int


class TraceConsolidator:
    """Promotes repeated, consistent state transitions into candidate rules."""

    def __init__(
        self,
        db: DeltaCoreDB,
        *,
        min_support: int = 3,
        default_confidence: float = 0.7,
    ) -> None:
        self.db = db
        self.min_support = max(1, min_support)
        self.default_confidence = default_confidence

    def consolidate_env(
        self,
        *,
        env_id: str,
        domain: str,
        condition_pattern: str = "repeated_verified_transition",
        status: str = "candidate",
        evidence_prefix: str = "trace",
    ) -> ConsolidationResult:
        store = SQLiteTransitionStore(self.db, env_id=env_id)
        transitions = store.get_all_transitions()
        if not transitions:
            return ConsolidationResult([], 0, 0)

        buckets: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for idx, item in enumerate(transitions):
            state = item.get("state") or {}
            action = str(item.get("action") or "").strip()
            if not action:
                continue
            limits = state.get("technical_limits")
            regime = compute_regime_signature(limits if isinstance(limits, list) else None)
            buckets.setdefault((regime, action), []).append(
                {
                    "step": idx,
                    "next_state": item.get("next_state") or {},
                }
            )

        promoted: list[str] = []
        skipped = 0

        for (regime, action), entries in buckets.items():
            if len(entries) < self.min_support:
                skipped += 1
                continue

            if any(bool((e.get("next_state") or {}).get("failed")) for e in entries):
                skipped += 1
                continue

            digest = hashlib.sha256(
                json.dumps(
                    {"domain": domain, "regime": regime, "action": action},
                    sort_keys=True,
                ).encode("utf-8")
            ).hexdigest()[:12]
            rule_id = f"auto-{domain}-{digest}"
            evidence_ids = [f"{evidence_prefix}:{env_id}:{e['step']}" for e in entries]

            self.db.upsert_regime_rule(
                rule_id=rule_id,
                domain=domain,
                condition_pattern=condition_pattern,
                action_rule=action,
                regime_signature=regime,
                confidence=self.default_confidence,
                status=status,
                source_session_id=env_id,
                evidence_ids=evidence_ids,
            )
            promoted.append(rule_id)

        self.db.log_audit(
            "trace_consolidation_completed",
            {
                "env_id": env_id,
                "domain": domain,
                "promoted_rule_ids": promoted,
                "skipped_groups": skipped,
                "total_transitions": len(transitions),
            },
            session_id=env_id,
        )
        return ConsolidationResult(promoted, skipped, len(transitions))