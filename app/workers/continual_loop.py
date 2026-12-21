
"""
=============================================================
DeltaCore Agent - Autonomous Continual Learning Worker

File    : app/workers/continual_loop.py
Version : 3.2 Phase 3.4

Responsibilities
----------------
- Contradiction evaluation and quarantine
- Trace consolidation
- Evidence-gated knowledge promotion
- Regime-aware learning orchestration
- Promotion and replay-attempt budgets
- Cycle-level performance telemetry
- Concurrent cycle protection
- Background learning lifecycle

Design Principles
-----------------
- Fail closed on hard contradictions
- Preserve existing safety gates
- Require distinct promotion provenance
- Avoid unbounded candidate replay attempts
- Maintain backward-compatible public interfaces
=============================================================
"""

from __future__ import annotations

import asyncio
import logging
import math
import threading
import time

from dataclasses import dataclass, field
from typing import Any

from app.memory.consolidator import TraceConsolidator
from app.memory.contradiction_hook import (
    PostToolContradictionHook,
)
from app.memory.db import DeltaCoreDB
from app.memory.memory_governor import MemoryGovernor, MemoryPlan
from app.memory.state_graph import SymbolicStateGraph


logger = logging.getLogger(__name__)


# ==========================================================
# Cycle Summary
# ==========================================================

@dataclass(frozen=True)
class CycleSummary:

    domain: str

    env_id: str

    quarantined_by_hook: list[str]

    consolidated_candidates: list[str]

    promoted_rules: list[str]

    # Backward-compatible additional telemetry

    regime_signature: str = ""

    run_id: str | None = None

    hard_contradiction: bool = False

    promotion_attempts: int = 0

    rejected_promotions: int = 0

    candidates_available: int = 0

    promotion_gate_reason: str = ""

    elapsed_ms: float = 0.0

    timings_ms: dict[str, float] = field(
        default_factory=dict
    )

    holdout_env_id: str | None = None
    promotion_rejections: dict[str, str] = field(default_factory=dict)
    preserved_rule_ids: list[str] = field(default_factory=list)
    quarantined_by_consolidation: list[str] = field(default_factory=list)
    consolidation_checkpoint: int = 0
    scanned_transitions: int = 0
    deferred_rule_ids: list[str] = field(default_factory=list)
    memory_plan: MemoryPlan | None = None
    memory_assessment_error: str | None = None


# ==========================================================
# Validation Utilities
# ==========================================================

def _is_hard_contradiction(
    failure: dict[str, Any],
) -> bool:

    result = failure.get("result")
    if not isinstance(result, dict):
        return True
    # Fail closed on any explicit failure or contradiction signal.
    return bool(
        result.get("invariant_ok") is False
        or result.get("ok") is False
        or result.get("failed") is True
        or result.get("violations")
        or result.get("contradicted_rule_ids")
        or result.get("violated_rule_ids")
        or result.get("failed_rule_ids")
        or result.get("contradiction")
    )


def _valid_number(
    value: Any,
) -> bool:

    if isinstance(value, bool):
        return False

    if not isinstance(value, (int, float)):
        return False

    return math.isfinite(float(value))


def _elapsed_ms(
    started: float,
) -> float:

    return round(
        (time.perf_counter() - started) * 1000,
        3,
    )


def _unique_ids(
    values: list[str],
) -> list[str]:

    return sorted(
        {
            str(value)
            for value in values
            if value is not None
        }
    )


# ==========================================================
# Autonomous Learning Worker
# ==========================================================

class AutonomousLearningWorker:

    """
    Coordinates governed continual learning.

    A learning cycle executes:

        1. Contradiction evaluation
        2. Hard contradiction veto
        3. Trace consolidation
        4. Promotion eligibility checks
        5. Bounded candidate replay
        6. Cycle telemetry

    Rule-specific contradiction attribution remains
    the responsibility of PostToolContradictionHook.
    """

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
        max_replay_attempts_per_cycle: int | None = 32,
    ) -> None:

        if not _valid_number(poll_interval_sec):
            raise ValueError(
                "poll_interval_sec must be finite."
            )

        if poll_interval_sec <= 0:
            raise ValueError(
                "poll_interval_sec must be positive."
            )

        if min_support < 1:
            raise ValueError(
                "min_support must be at least 1."
            )

        if not (
            _valid_number(min_pass_rate)
            and 0.0 <= min_pass_rate <= 1.0
        ):
            raise ValueError(
                "min_pass_rate must be between 0 and 1."
            )

        if not (
            _valid_number(min_retention_score)
            and 0.0 <= min_retention_score <= 1.0
        ):
            raise ValueError(
                "min_retention_score must be between 0 and 1."
            )

        if not (
            _valid_number(min_ood_delta)
            and -1.0 <= min_ood_delta <= 1.0
        ):
            raise ValueError(
                "min_ood_delta must be between -1 and 1."
            )

        self.db = db
        self.memory_governor = MemoryGovernor(db)

        self.graph = SymbolicStateGraph(db)

        self.consolidator = TraceConsolidator(
            db,
            min_support=min_support,
        )

        self.hook = PostToolContradictionHook(
            db,
            graph=self.graph,
        )

        self.poll_interval_sec = float(
            poll_interval_sec
        )

        self.min_support = min_support

        self.min_pass_rate = min_pass_rate

        self.min_retention_score = (
            min_retention_score
        )

        self.min_ood_delta = min_ood_delta

        self.max_promotions_per_cycle = max(
            0,
            int(max_promotions_per_cycle),
        )

        self.max_replay_attempts_per_cycle = (
            None
            if max_replay_attempts_per_cycle is None
            else max(
                0,
                int(max_replay_attempts_per_cycle),
            )
        )

        # Serialize learning cycles within this worker.
        self._cycle_lock = threading.RLock()

    # ======================================================
    # Promotion Eligibility
    # ======================================================

    def _promotion_gate(
        self,
        *,
        cap: int,
        retention_score: float | None,
        ood_pass_rate_delta: float | None,
        run_id: str | None,
        source_run_id: str | None,
    ) -> tuple[bool, str]:

        if cap <= 0:
            return False, "PROMOTION_DISABLED"

        if not run_id or not str(run_id).strip():
            return False, "MISSING_RUN_ID"

        if not source_run_id or not str(source_run_id).strip():
            return False, "MISSING_SOURCE_RUN_ID"

        if str(run_id).strip() == str(source_run_id).strip():
            return False, "SAME_RUN_PROVENANCE"

        if not _valid_number(retention_score):
            return False, "INVALID_RETENTION_SCORE"

        if not _valid_number(ood_pass_rate_delta):
            return False, "INVALID_OOD_DELTA"

        if not 0.0 <= float(retention_score) <= 1.0:
            return False, "RETENTION_OUT_OF_RANGE"

        if not -1.0 <= float(ood_pass_rate_delta) <= 1.0:
            return False, "OOD_DELTA_OUT_OF_RANGE"

        if retention_score < self.min_retention_score:
            return False, "RETENTION_THRESHOLD_FAILED"

        if ood_pass_rate_delta < self.min_ood_delta:
            return False, "OOD_THRESHOLD_FAILED"

        return True, "ELIGIBLE"

    # ======================================================
    # Public Learning Cycle
    # ======================================================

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
        holdout_env_id: str | None = None,
    ) -> CycleSummary:

        with self._cycle_lock:

            return self._execute_cycle(
                domain=domain,
                env_id=env_id,
                regime_signature=regime_signature,
                recent_tool_failures=recent_tool_failures,
                retention_score=retention_score,
                ood_pass_rate_delta=ood_pass_rate_delta,
                run_id=run_id,
                source_run_id=source_run_id,
                holdout_env_id=holdout_env_id,
                max_promotions_per_cycle=(
                    max_promotions_per_cycle
                ),
            )

    # ======================================================
    # Internal Learning Pipeline
    # ======================================================

    def _execute_cycle(
        self,
        *,
        domain: str,
        env_id: str,
        regime_signature: str,
        recent_tool_failures: list[dict[str, Any]] | None,
        retention_score: float | None,
        ood_pass_rate_delta: float | None,
        run_id: str | None,
        source_run_id: str | None,
        max_promotions_per_cycle: int | None,
        holdout_env_id: str | None,
    ) -> CycleSummary:

        started = time.perf_counter()
        domain, env_id, regime_signature = domain.strip(), env_id.strip(), regime_signature.strip()
        if not domain or not env_id or not regime_signature:
            raise ValueError("domain, env_id and regime_signature are required")
        holdout_env_id = (holdout_env_id or "").strip() or None
        promotion_rejections: dict[str, str] = {}

        timings: dict[str, float] = {}

        failures = list(
            recent_tool_failures or []
        )

        quarantined: list[str] = []

        promoted: list[str] = []

        consolidated: list[str] = []

        attempts = 0

        rejected = 0

        candidates_available = 0

        # ==================================================
        # Stage 1: Contradiction Evaluation
        # ==================================================

        stage_started = time.perf_counter()

        for failure in failures:

            if not isinstance(failure, dict):
                raise ValueError(
                    "Each tool failure must be a dictionary."
                )

            raw_result = failure.get("result")

            result_dict = (
                dict(raw_result)
                if isinstance(raw_result, dict)
                else {"ok": False}
            )

            report = self.hook.evaluate_tool_result(
                domain=domain,
                tool_name=str(
                    failure.get("tool_name")
                    or "unknown_tool"
                ),
                result=result_dict,
                regime_signature=regime_signature,
                run_id=run_id,
            )

            quarantined.extend(
                report.quarantined_rule_ids or []
            )

        timings["contradiction_hook"] = (
            _elapsed_ms(stage_started)
        )

        # ==================================================
        # Stage 2: Hard Contradiction Veto
        # ==================================================

        hard_contradiction = bool(quarantined) or any(
            _is_hard_contradiction(failure)
            for failure in failures
        )

        if hard_contradiction:

            summary = CycleSummary(
                domain=domain,
                env_id=env_id,
                regime_signature=regime_signature,
                run_id=run_id,
                quarantined_by_hook=_unique_ids(
                    quarantined
                ),
                consolidated_candidates=[],
                promoted_rules=[],
                holdout_env_id=holdout_env_id,
                hard_contradiction=True,
                promotion_gate_reason=(
                    "HARD_CONTRADICTION_VETO"
                ),
                elapsed_ms=_elapsed_ms(started),
                timings_ms=timings,
            )

            self._log_summary(summary)

            return summary

        # ==================================================
        # Stage 3: Trace Consolidation
        # ==================================================

        stage_started = time.perf_counter()

        cons = self.consolidator.consolidate_env(
            env_id=env_id,
            domain=domain,
            regime_signature=regime_signature,
            run_id=run_id,
        )

        consolidated = list(
            cons.created_candidate_ids or []
        )

        timings["consolidation"] = (
            _elapsed_ms(stage_started)
        )

        # ==================================================
        # Stage 4: Promotion Governance
        # ==================================================

        cap = (
            self.max_promotions_per_cycle
            if max_promotions_per_cycle is None
            else max(
                0,
                int(max_promotions_per_cycle),
            )
        )

        can_promote, gate_reason = (
            self._promotion_gate(
                cap=cap,
                retention_score=retention_score,
                ood_pass_rate_delta=ood_pass_rate_delta,
                run_id=run_id,
                source_run_id=source_run_id,
            )
        )

        # ==================================================
        # Stage 5: Candidate Replay
        # ==================================================

        if can_promote and cons.quarantined_rule_ids:
            can_promote, gate_reason = False, "CONSOLIDATION_CONTRADICTION_VETO"
        if can_promote and not holdout_env_id:
            can_promote, gate_reason = False, "MISSING_HOLDOUT_ENV"
        elif can_promote and holdout_env_id == env_id:
            can_promote, gate_reason = False, "HOLDOUT_ENV_EQUALS_DISCOVERY"

        if can_promote:

            stage_started = time.perf_counter()

            candidates = list(
                self.graph.list_candidates(
                    domain=domain,
                    regime_signature=regime_signature,
                )
            )

            candidates = [c for c in candidates if c.get("source_session_id") == env_id]
            candidates.sort(key=lambda c: (str(c.get("created_at", "")), str(c.get("rule_id", ""))))
            candidates_available = len(candidates)

            timings["candidate_retrieval"] = (
                _elapsed_ms(stage_started)
            )

            stage_started = time.perf_counter()

            attempted_ids: set[str] = set()

            for candidate in candidates:

                if len(promoted) >= cap:
                    break

                replay_budget = (
                    self.max_replay_attempts_per_cycle
                )

                if (
                    replay_budget is not None
                    and attempts >= replay_budget
                ):

                    gate_reason = (
                        "REPLAY_ATTEMPT_BUDGET_EXHAUSTED"
                    )

                    break

                raw_rule_id = candidate.get(
                    "rule_id"
                )

                if not raw_rule_id:
                    continue

                rid = str(raw_rule_id)

                if rid in attempted_ids:
                    continue

                attempted_ids.add(rid)

                attempts += 1

                replay_started = time.perf_counter()

                result = (
                    self.graph.replay_and_promote_candidate(
                        rid,
                        env_id=holdout_env_id,
                        min_support=self.min_support,
                        min_pass_rate=self.min_pass_rate,
                        retention_score=retention_score,
                        ood_pass_rate_delta=(
                            ood_pass_rate_delta
                        ),
                        min_retention_score=(
                            self.min_retention_score
                        ),
                        min_ood_delta=self.min_ood_delta,
                        run_id=run_id,
                        source_run_id=source_run_id,
                    )
                )

                replay_elapsed = _elapsed_ms(
                    replay_started
                )

                logger.debug(
                    "Candidate replay | rule=%s | "
                    "promoted=%s | elapsed_ms=%.3f",
                    rid,
                    result.promoted,
                    replay_elapsed,
                )

                if result.promoted:

                    promoted.append(rid)

                else:

                    rejected += 1
                    promotion_rejections[rid] = result.reason

            timings["candidate_replay"] = (
                _elapsed_ms(stage_started)
            )

        # ==================================================
        # Stage 6: Cycle Summary
        # ==================================================

        if gate_reason == "ELIGIBLE":
            if promoted:
                gate_reason = "PROMOTED_INDEPENDENT_HOLDOUT"
            elif rejected:
                gate_reason = "HOLDOUT_REJECTED"
            elif not candidates_available:
                gate_reason = "NO_CANDIDATES"

        # Read-only maintenance assessment after learning. A plan is not
        # authorization to archive. Never reuse promotion retention metrics.
        memory_plan = None
        memory_error = None
        stage_started = time.perf_counter()
        try:
            if self.db.get_memory_policy(domain=domain, regime_signature=regime_signature) is not None:
                memory_plan = self.memory_governor.plan(
                    domain=domain, regime_signature=regime_signature,
                    incoming=len(set(cons.deferred_rule_ids)),
                )
        except Exception as exc:
            # Learning transactions may already be committed; report the
            # assessment failure rather than implying they were rolled back.
            memory_error = type(exc).__name__
            logger.exception("Memory assessment failed")
        timings["memory_assessment"] = _elapsed_ms(stage_started)

        summary = CycleSummary(
            domain=domain,
            env_id=env_id,
            regime_signature=regime_signature,
            run_id=run_id,
            quarantined_by_hook=_unique_ids(
                quarantined
            ),
            consolidated_candidates=consolidated,
            promoted_rules=promoted,
            holdout_env_id=holdout_env_id,
            promotion_rejections=promotion_rejections,
            preserved_rule_ids=cons.preserved_rule_ids,
            quarantined_by_consolidation=cons.quarantined_rule_ids,
            consolidation_checkpoint=cons.checkpoint,
            scanned_transitions=cons.scanned_transitions,
            deferred_rule_ids=list(cons.deferred_rule_ids),
            memory_plan=memory_plan,
            memory_assessment_error=memory_error,
            hard_contradiction=False,
            promotion_attempts=attempts,
            rejected_promotions=rejected,
            candidates_available=candidates_available,
            promotion_gate_reason=gate_reason,
            elapsed_ms=_elapsed_ms(started),
            timings_ms=timings,
        )

        self._log_summary(summary)

        return summary

    # ======================================================
    # Structured Telemetry
    # ======================================================

    @staticmethod
    def _log_summary(
        summary: CycleSummary,
    ) -> None:

        if summary.memory_plan is not None:
            logger.info("Memory assessment | plan=%s | deferred=%d",
                        summary.memory_plan, len(summary.deferred_rule_ids))
        logger.info(
            "Learning cycle | domain=%s | env=%s | "
            "regime=%s | run=%s | quarantined=%d | "
            "consolidated=%d | promoted=%d | "
            "attempts=%d | rejected=%d | "
            "candidates=%d | gate=%s | "
            "elapsed_ms=%.3f | timings=%s",
            summary.domain,
            summary.env_id,
            summary.regime_signature,
            summary.run_id,
            len(summary.quarantined_by_hook),
            len(summary.consolidated_candidates),
            len(summary.promoted_rules),
            summary.promotion_attempts,
            summary.rejected_promotions,
            summary.candidates_available,
            summary.promotion_gate_reason,
            summary.elapsed_ms,
            summary.timings_ms,
        )

    # ======================================================
    # Background Learning Service
    # ======================================================

    async def serve_forever(
        self,
        targets: list[tuple[str, str, str]],
    ) -> None:

        logger.info(
            "Autonomous learning worker started | "
            "targets=%d | interval=%.2fs",
            len(targets),
            self.poll_interval_sec,
        )

        try:

            while True:

                for (
                    domain,
                    env_id,
                    regime_signature,
                ) in targets:

                    try:

                        # Keep execution on the owning thread
                        # until DB thread safety is verified.
                        self.run_cycle(
                            domain=domain,
                            env_id=env_id,
                            regime_signature=regime_signature,
                        )

                    except asyncio.CancelledError:
                        raise

                    except Exception:

                        logger.exception(
                            "Learning cycle failed | "
                            "domain=%s | env=%s | regime=%s",
                            domain,
                            env_id,
                            regime_signature,
                        )

                    await asyncio.sleep(0)

                await asyncio.sleep(
                    self.poll_interval_sec
                )

        except asyncio.CancelledError:

            logger.info(
                "Autonomous learning worker cancelled."
            )

            raise
