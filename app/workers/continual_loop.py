from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any

from app.memory.consolidator import TraceConsolidator
from app.memory.contradiction_hook import PostToolContradictionHook
from app.memory.db import DeltaCoreDB
from app.memory.state_graph import SymbolicStateGraph


@dataclass(frozen=True)
class CycleSummary:
    domain: str
    env_id: str
    quarantined_by_hook: list[str]
    consolidated_candidates: list[str]
    promoted_rules: list[str]


class AutonomousLearningWorker:
    """Runs contradiction quarantine, trace consolidation, and gated promotion off the API path."""

    def __init__(
        self,
        db: DeltaCoreDB,
        *,
        poll_interval_sec: float = 300.0,
        min_support: int = 3,
        min_pass_rate: float = 1.0,
        min_retention_score: float = 0.90,
        min_ood_delta: float = -0.05,
        max_promotions_per_cycle: int = 3,
    ) -> None:
        self.db = db
        self.graph = SymbolicStateGraph(db)
        self.consolidator = TraceConsolidator(db, min_support=min_support)
        self.hook = PostToolContradictionHook(db, graph=self.graph)
        self.poll_interval_sec = poll_interval_sec
        self.min_support = min_support
        self.min_pass_rate = min_pass_rate
        self.min_retention_score = min_retention_score
        self.min_ood_delta = min_ood_delta
        self.max_promotions_per_cycle = max(0, int(max_promotions_per_cycle))

    def run_cycle(
        self,
        *,
        domain: str,
        env_id: str,
        regime_signature: str,
        recent_tool_failures: list[dict[str, Any]] | None = None,
        retention_score: float | None = None,
        ood_pass_rate_delta: float | None = None,
        run_id: str | None = None,
        source_run_id: str | None = None,
        max_promotions_per_cycle: int | None = None,
    ) -> CycleSummary:
        quarantined: list[str] = []
        for failure in recent_tool_failures or []:
            report = self.hook.evaluate_tool_result(
                domain=domain,
                tool_name=str(failure.get("tool_name") or "unknown_tool"),
                result=dict(failure.get("result") or {"ok": False}),
                regime_signature=regime_signature,
                run_id=run_id,
            )
            quarantined.extend(report.quarantined_rule_ids)

        cons = self.consolidator.consolidate_env(
            env_id=env_id,
            domain=domain,
            run_id=run_id,
        )

        cap = (
            self.max_promotions_per_cycle
            if max_promotions_per_cycle is None
            else max(0, int(max_promotions_per_cycle))
        )
        distinct_run = source_run_id is None or run_id is None or str(source_run_id) != str(run_id)
        can_promote = (
            cap > 0
            and distinct_run
            and retention_score is not None
            and ood_pass_rate_delta is not None
        )

        promoted: list[str] = []
        if can_promote:
            for cand in self.graph.list_candidates(domain=domain, regime_signature=regime_signature):
                if len(promoted) >= cap:
                    break
                rid = str(cand["rule_id"])
                res = self.graph.replay_and_promote_candidate(
                    rid,
                    env_id=env_id,
                    min_support=self.min_support,
                    min_pass_rate=self.min_pass_rate,
                    retention_score=retention_score,
                    ood_pass_rate_delta=ood_pass_rate_delta,
                    min_retention_score=self.min_retention_score,
                    min_ood_delta=self.min_ood_delta,
                    run_id=run_id,
                )
                if res.promoted:
                    promoted.append(rid)

        return CycleSummary(
            domain=domain,
            env_id=env_id,
            quarantined_by_hook=sorted(set(quarantined)),
            consolidated_candidates=list(cons.promoted_rule_ids),
            promoted_rules=promoted,
        )

    async def serve_forever(self, targets: list[tuple[str, str, str]]) -> None:
        while True:
            for domain, env_id, regime_signature in targets:
                self.run_cycle(
                    domain=domain,
                    env_id=env_id,
                    regime_signature=regime_signature,
                )
            await asyncio.sleep(self.poll_interval_sec)