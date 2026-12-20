"""Bounded 10-to-3 retry loop with transferred rules, planning, and fallback handling."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from uuid import uuid4

from app.core.guardrails import GuardrailEngine
from app.core.llm_router import LLMRouter
from app.memory.db import compute_regime_signature
from app.pipeline.extractor import ConstraintExtractor
from app.pipeline.generator import DivergentGenerator
from app.pipeline.judge import RealityCheckJudge
from app.pipeline.planner import ExecutionPlan, HierarchicalPlanner
from app.schemas import AdvisoryRequest, AdvisoryResponse, SolutionCandidate

_RULE_ID_RE = re.compile(r"^\[([^|\]]+)\|")
_MAX_FEEDBACK_ITEMS = 12


class AdvisoryOrchestrator:
    """Coordinates Extract -> Plan -> Generate(10) -> Isolated Judge -> Top-3 with retries."""

    def __init__(
        self,
        router: LLMRouter,
        guardrails: GuardrailEngine,
        *,
        extractor: ConstraintExtractor | None = None,
        generator: DivergentGenerator | None = None,
        judge: RealityCheckJudge | None = None,
        planner: HierarchicalPlanner | None = None,
        max_retries: int = 3,
        target_top_k: int = 3,
        min_score_threshold: float = 8.0,
    ) -> None:
        if max_retries < 1:
            raise ValueError("max_retries must be at least 1.")
        if target_top_k < 1:
            raise ValueError("target_top_k must be at least 1.")
        self.router = router
        self.guardrails = guardrails
        self.extractor = extractor or ConstraintExtractor()
        self.generator = generator or DivergentGenerator(router)
        self.judge = judge or RealityCheckJudge(router, min_score_threshold=min_score_threshold)
        self.planner = planner or HierarchicalPlanner(max_consecutive_failures=2)
        self.max_retries = max_retries
        self.target_top_k = target_top_k
        self.min_score_threshold = min_score_threshold

    @staticmethod
    def _build_seed_feedback(transferred_rules: Sequence[str]) -> list[str]:
        cleaned = [rule.strip() for rule in transferred_rules if rule and rule.strip()]
        if not cleaned:
            return []
        bounded = cleaned[:8]
        return [f"Transferred verified rule: {rule}" for rule in bounded]

    @staticmethod
    def _extract_transferred_rule_ids(
        transferred_rules: Sequence[str],
        regime_matched_rules: Sequence[Mapping[str, object]] | None = None,
    ) -> list[str]:
        rule_ids: set[str] = set()
        for rule in regime_matched_rules or ():
            rid = rule.get("rule_id")
            if rid:
                rule_ids.add(str(rid).strip())
        for item in transferred_rules:
            if not item or not item.strip():
                continue
            match = _RULE_ID_RE.match(item.strip())
            if match:
                rule_ids.add(match.group(1).strip())
        return sorted(rule_ids)

    @classmethod
    def _count_transferred_rules(
        cls,
        transferred_rules: Sequence[str],
        seed_feedback: Sequence[str],
        regime_matched_rules: Sequence[Mapping[str, object]] | None = None,
    ) -> int:
        rule_ids = cls._extract_transferred_rule_ids(transferred_rules, regime_matched_rules)
        if rule_ids:
            return len(rule_ids)
        return max(len(seed_feedback), len(regime_matched_rules or ()))

    @staticmethod
    def _merge_best_candidate(
        best_seen: dict[str, SolutionCandidate],
        candidate: SolutionCandidate,
    ) -> None:
        existing = best_seen.get(candidate.id)
        if existing is None:
            best_seen[candidate.id] = candidate
            return
        new_score = candidate.score.overall if candidate.score is not None else -1.0
        old_score = existing.score.overall if existing.score is not None else -1.0
        if new_score > old_score:
            best_seen[candidate.id] = candidate

    @staticmethod
    def _plan_diagnostics(plan: ExecutionPlan) -> dict[str, object]:
        return {
            "plan_revision": plan.revision,
            "consecutive_failures": plan.consecutive_failures,
            "replan_history": list(plan.replan_history),
            "sub_goals": [
                {
                    "id": goal.id,
                    "title": goal.title,
                    "strategy": goal.strategy,
                    "status": goal.status,
                    "attempts": goal.attempts,
                }
                for goal in plan.sub_goals
            ],
        }

    async def run(
        self,
        payload: AdvisoryRequest,
        *,
        run_id: str | None = None,
        transferred_rules: Sequence[str] = (),
        regime_matched_rules: Sequence[Mapping[str, object]] | None = None,
    ) -> AdvisoryResponse:
        active_run_id = run_id or str(uuid4())
        constraints = self.extractor.extract(payload)
        limits = getattr(constraints, "technical_limits", None)
        regime_signature = compute_regime_signature(limits if isinstance(limits, list) else None)
        plan = self.planner.decompose(constraints)
        active_goal = plan.next_pending()

        seed_feedback = self._build_seed_feedback(transferred_rules)
        transferred_rule_ids = self._extract_transferred_rule_ids(
            transferred_rules,
            regime_matched_rules,
        )
        transferred_rule_count = self._count_transferred_rules(
            transferred_rules,
            seed_feedback,
            regime_matched_rules,
        )
        rejection_feedback: list[str] = list(seed_feedback)
        best_seen: dict[str, SolutionCandidate] = {}
        attempts_run = 0
        course_corrections = 0

        base_diagnostics: dict[str, object] = {
            "provider": self.router.settings.llm_provider,
            "domain": constraints.domain,
            "regime_signature": regime_signature,
            "min_score_threshold": self.min_score_threshold,
            "transferred_rule_count": transferred_rule_count,
            "transferred_rule_ids": transferred_rule_ids,
            "judge_isolated": True,
        }

        for attempt in range(1, self.max_retries + 1):
            attempts_run = attempt
            batch = await self.generator.generate(
                constraints,
                run_id=active_run_id,
                guardrails=self.guardrails,
                attempt=attempt,
                rejection_feedback=rejection_feedback,
            )

            # Halt immediately if an identical candidate batch repeats across retry cycles.
            state_signature = [
                {
                    "category": c.category,
                    "title": c.title,
                    "summary": c.summary,
                    "first_experiment": c.first_experiment,
                }
                for c in batch.candidates
            ]
            self.guardrails.check_and_record_state(active_run_id, state_signature)

            # Isolation boundary: ONLY batch.candidates crosses into the Judge (zero CoT).
            judgement = await self.judge.evaluate(
                constraints,
                batch.candidates,
                run_id=active_run_id,
                guardrails=self.guardrails,
                attempt=attempt,
            )

            for cand in judgement.scored_candidates:
                self._merge_best_candidate(best_seen, cand)

            if len(judgement.passing_candidates) >= self.target_top_k:
                if active_goal is not None:
                    plan, _ = self.planner.record_outcome(
                        plan,
                        active_goal.id,
                        success=True,
                        detail=f"attempt {attempt} cleared threshold",
                    )
                top_three = judgement.passing_candidates[: self.target_top_k]
                total_cost = float(self.guardrails.get_run_cost(active_run_id))
                return AdvisoryResponse(
                    run_id=active_run_id,
                    status="completed",
                    top_solutions=top_three,
                    total_cost_usd=total_cost,
                    retries_used=attempt - 1,
                    fallback_used=False,
                    diagnostics={
                        **base_diagnostics,
                        "attempts_run": attempts_run,
                        "evaluated_candidates": len(judgement.scored_candidates),
                        "passing_count": len(judgement.passing_candidates),
                        "course_corrections": course_corrections,
                        **self._plan_diagnostics(plan),
                    },
                )

            if active_goal is not None:
                plan, replanned = self.planner.record_outcome(
                    plan,
                    active_goal.id,
                    success=False,
                    detail=f"attempt {attempt} below threshold ({len(judgement.passing_candidates)}/{self.target_top_k})",
                )
                if replanned:
                    course_corrections += 1
                    active_goal = plan.next_pending()

            bounded_judge_feedback = list(judgement.rejection_feedback)[-_MAX_FEEDBACK_ITEMS:]
            rejection_feedback = [
                *seed_feedback,
                *bounded_judge_feedback,
                *(
                    [f"Course correction active: {plan.replan_history[-1]}"]
                    if plan.replan_history
                    else []
                ),
            ]

        ranked_fallback = sorted(
            best_seen.values(),
            key=lambda c: (-(c.score.overall if c.score is not None else -1.0), c.id),
        )[: self.target_top_k]
        passing_in_fallback = sum(
            1
            for c in ranked_fallback
            if c.score is not None and c.score.overall >= self.min_score_threshold
        )
        total_cost = float(self.guardrails.get_run_cost(active_run_id))
        return AdvisoryResponse(
            run_id=active_run_id,
            status="partial_fallback",
            top_solutions=ranked_fallback,
            total_cost_usd=total_cost,
            retries_used=max(0, attempts_run - 1),
            fallback_used=True,
            diagnostics={
                **base_diagnostics,
                "attempts_run": attempts_run,
                "passing_count": passing_in_fallback,
                "course_corrections": course_corrections,
                "fallback_reason": "insufficient_candidates_meeting_threshold",
                **self._plan_diagnostics(plan),
            },
        )