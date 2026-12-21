"""V3.2 Phase 3.2: read-only, deterministic memory maintenance planning.
No lifecycle changes or capacity enforcement occur in this module.
"""
from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime, UTC, timedelta
import math
from app.memory.db import DeltaCoreDB

@dataclass(frozen=True)
class MemoryPlan:
    domain: str
    regime_signature: str
    budget: int | None
    operational_count: int
    required_slots: int
    proposed_archive_ids: tuple[str, ...]
    blocked_slots: int
    reason: str

class MemoryGovernor:
    def __init__(self, db: DeltaCoreDB, *, stale_days: int = 30,
                 min_active_to_keep: int = 1):
        if type(stale_days) is not int or stale_days < 1:
            raise ValueError('stale_days must be a positive integer')
        if type(min_active_to_keep) is not int or min_active_to_keep < 0:
            raise ValueError('min_active_to_keep must be nonnegative')
        self.db = db
        self.stale_days = stale_days
        self.min_active_to_keep = min_active_to_keep

    @staticmethod
    def _date(value):
        try:
            result = datetime.fromisoformat(value)
            return result.astimezone(UTC) if result.tzinfo else None
        except (ValueError, TypeError, OverflowError):
            return None

    def plan(self, *, domain: str, regime_signature: str,
             incoming: int = 0, now: datetime | None = None) -> MemoryPlan:
        if type(incoming) is not int or incoming < 0:
            raise ValueError('incoming must be nonnegative')
        now = now or datetime.now(UTC)
        if now.tzinfo is None or now.utcoffset() is None:
            raise ValueError('now must be timezone aware')
        cutoff = now - timedelta(days=self.stale_days)
        with self.db.connection() as conn:
            conn.execute('BEGIN')
            policy = conn.execute('SELECT max_operational_rules FROM memory_policies_v32 WHERE domain=? AND regime_signature=?', (domain, regime_signature)).fetchone()
            rows = conn.execute('''SELECT r.*, COALESCE(m.protected,0) AS protected,
                COALESCE(m.usage_count,0) AS usage_count,m.last_used_at
                FROM rules r LEFT JOIN memory_rule_metadata_v32 m ON r.rule_id=m.rule_id
                WHERE r.domain=? AND r.regime_signature=? AND r.status IN ('active','candidate','downgraded')''', (domain, regime_signature)).fetchall()
        count = len(rows)
        budget = int(policy[0]) if policy else None
        need = max(0,count+incoming-budget) if budget is not None else 0
        eligible = []
        active = sum(r['status']=='active' for r in rows)
        for r in rows:
            if r['status'] != 'active' or r['protected'] or not r['last_used_at']:
                continue  # Unknown usage is not evidence of staleness.
            dates = [self._date(r[k]) for k in ('created_at','updated_at','last_used_at')]
            if any(d is None for d in dates) or max(dates) > cutoff:
                continue
            confidence = float(r['confidence'])
            if not math.isfinite(confidence) or not 0 <= confidence <= 1:
                continue
            if r['usage_count'] < 1 or r['success_count'] < 0 or r['failure_count'] < 0:
                continue
            reliability = (r['success_count']+1)/(r['success_count']+r['failure_count']+2)
            score = .5*confidence + .3*reliability + .2*(1-math.exp(-r['usage_count']/10))
            eligible.append((score,max(dates),r['rule_id']))
        eligible.sort()
        ids = tuple(x[2] for x in eligible[:min(need,max(0,active-self.min_active_to_keep))])
        blocked = need-len(ids)
        reason = 'NO_POLICY' if budget is None else 'WITHIN_BUDGET' if not need else 'INSUFFICIENT_SAFE_CAPACITY' if blocked else 'REVIEW_REQUIRED'
        return MemoryPlan(domain,regime_signature,budget,count,need,ids,blocked,reason)
