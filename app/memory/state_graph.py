"""Cross-session rule transfer and >= 60% context compaction via symbolic rules."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

from app.memory.db import DeltaCoreDB, utc_now_iso


@dataclass(frozen=True)
class CompactionResult:
    """Compact symbolic representation and measured byte-level reduction ratio."""

    domain: str
    active_rules: list[dict[str, Any]]
    compacted_payload: dict[str, Any]
    raw_chars: int
    compacted_chars: int
    reduction_ratio: float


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
    ) -> str:
        """Persist or replace a verified symbolic rule after PII scrubbing."""
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("confidence must be between 0.0 and 1.0.")

        rid = rule_id or str(uuid4())
        now = utc_now_iso()
        clean_domain = self.db.scrub_text(domain.strip())
        clean_cond = self.db.scrub_text(condition_pattern.strip())
        clean_action = self.db.scrub_text(action_rule.strip())

        with self.db.connection() as conn:
            conn.execute(
                """
                INSERT INTO rules (
                    rule_id, domain, condition_pattern, action_rule,
                    confidence, status, success_count, failure_count,
                    source_session_id, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, 'active', 0, 0, ?, ?, ?)
                ON CONFLICT(rule_id) DO UPDATE SET
                    domain = excluded.domain,
                    condition_pattern = excluded.condition_pattern,
                    action_rule = excluded.action_rule,
                    confidence = excluded.confidence,
                    status = 'active',
                    source_session_id = excluded.source_session_id,
                    updated_at = excluded.updated_at
                """,
                (
                    rid,
                    clean_domain,
                    clean_cond,
                    clean_action,
                    confidence,
                    source_session_id,
                    now,
                    now,
                ),
            )
        self.db.log_audit(
            "rule_recorded",
            {"rule_id": rid, "domain": clean_domain, "confidence": confidence},
            session_id=source_session_id,
        )
        return rid

    def get_rule(self, rule_id: str) -> dict[str, Any] | None:
        with self.db.connection() as conn:
            row = conn.execute("SELECT * FROM rules WHERE rule_id = ?", (rule_id,)).fetchone()
        return dict(row) if row is not None else None

    def get_active_rules(
        self,
        domain: str,
        *,
        min_confidence: float = 0.4,
        include_global: bool = True,
        limit: int = 12,
    ) -> list[dict[str, Any]]:
        """Retrieve active rules for cross-session transfer, ordered by confidence."""
        clean_domain = domain.strip()
        domains = (
            [clean_domain, "global"]
            if include_global and clean_domain != "global"
            else [clean_domain]
        )
        placeholders = ",".join("?" for _ in domains)
        query = (
            "SELECT * FROM rules "
            f"WHERE domain IN ({placeholders}) AND status = 'active' AND confidence >= ? "
            "ORDER BY confidence DESC, success_count DESC, updated_at DESC "
            "LIMIT ?"
        )
        with self.db.connection() as conn:
            rows = conn.execute(query, (*domains, min_confidence, limit)).fetchall()
        return [dict(row) for row in rows]

    def format_brief_for_prompt(self, domain: str, *, max_rules: int = 8) -> list[str]:
        rules = self.get_active_rules(domain, limit=max_rules)
        return [
            f"[{r['rule_id']}] IF {r['condition_pattern']} -> {r['action_rule']} "
            f"(conf={r['confidence']:.2f})"
            for r in rules
        ]

    def compact_context(
        self,
        raw_history: list[dict[str, Any]],
        *,
        domain: str,
        max_rules: int = 10,
    ) -> CompactionResult:
        """Replace verbose multi-turn history with active symbolic rules."""
        rules = self.get_active_rules(domain, limit=max_rules)
        compact_rules = [
            {
                "id": r["rule_id"],
                "if": r["condition_pattern"],
                "do": r["action_rule"],
                "c": round(float(r["confidence"]), 2),
            }
            for r in rules
        ]
        compacted_payload = {
            "domain": domain,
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
            active_rules=rules,
            compacted_payload=compacted_payload,
            raw_chars=raw_chars,
            compacted_chars=compacted_chars,
            reduction_ratio=round(ratio, 4),
        )