"""Bounded 10-to-3 retry loop (max_retries=3) and fallback handling."""

from __future__ import annotations

from uuid import uuid4

from app.core.guardrails import GuardrailEngine
from app.core.llm_router import LLMRouter
from app.pipeline.extractor import ConstraintExtractor
from app.pipeline.generator import DivergentGenerator
from app.pipeline.judge import RealityCheckJudge
from app.schemas import AdvisoryRequest, AdvisoryResponse, SolutionCandidate


class AdvisoryOrchestrator:
    """Coordinates Extract -> Generate(10) -> Isolated Judge -> Top-3 with bounded retries."""

    def __init__(
        self,
        router: LLMRouter,
        guardrails: GuardrailEngine,
        *,
        extractor: ConstraintExtractor | None = None,
        generator: DivergentGenerator | None = None,
        judge: RealityCheckJudge | None = None,
        max_retries: int = 3,
        target_top_k: int = 3,
        min_score_threshold: float = 8.0,
    ) -> None:
        self.router = router
        self.guardrails = guardrails
        self.extractor = extractor or ConstraintExtractor()
        self.generator = generator or DivergentGenerator(router)
        self.judge = judge or RealityCheckJudge(router, min_score_threshold=min_score_threshold)
        self.max_retries = max_retries
        self.target_top_k = target_top_k
        self.min_score_threshold = min_score_threshold

    async def run(self, payload: AdvisoryRequest, *, run_id: str | None = None) -> AdvisoryResponse:
        active_run_id = run_id or str(uuid4())
        constraints = self.extractor.extract(payload)

        rejection_feedback: list[str] = []
        best_seen: dict[str, SolutionCandidate] = {}
        attempts_run = 0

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
                existing = best_seen.get(cand.id)
                if existing is None or (
                    cand.score is not None
                    and existing.score is not None
                    and cand.score.overall > existing.score.overall
                ):
                    best_seen[cand.id] = cand

            if len(judgement.passing_candidates) >= self.target_top_k:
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
                        "provider": self.router.settings.llm_provider,
                        "domain": constraints.domain,
                        "attempts_run": attempts_run,
                        "evaluated_candidates": len(judgement.scored_candidates),
                        "passing_count": len(judgement.passing_candidates),
                        "min_score_threshold": self.min_score_threshold,
                        "judge_isolated": True,
                    },
                )

            rejection_feedback = judgement.rejection_feedback

        ranked_fallback = sorted(
            best_seen.values(),
            key=lambda c: (-(c.score.overall if c.score else 0.0), c.id),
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
                "provider": self.router.settings.llm_provider,
                "domain": constraints.domain,
                "attempts_run": attempts_run,
                "passing_count": passing_in_fallback,
                "min_score_threshold": self.min_score_threshold,
                "fallback_reason": "insufficient_candidates_meeting_threshold",
                "judge_isolated": True,
            },
        )