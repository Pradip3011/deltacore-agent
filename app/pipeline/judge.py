"""Isolated Reality-Check Judge (zero Generator CoT leakage, >= 8/10 threshold)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from app.core.guardrails import GuardrailEngine
from app.core.llm_router import LLMRequest, LLMRouter, ProviderCallError
from app.mcp.verifier_tool import LiveVerifierTool, VerificationOutcome
from app.pipeline.extractor import ExtractedConstraints
from app.schemas import CandidateScore, SolutionCandidate

# Strict allowlist: internal CoT, confidence tags, or generator metadata are never forwarded.
ALLOWED_CANDIDATE_FIELDS = (
    "id",
    "title",
    "category",
    "summary",
    "assumptions",
    "trade_offs",
    "first_experiment",
)

_SCORE_FIELDS = (
    "feasibility",
    "cost_effort",
    "time_to_impact",
    "real_world_risk",
)

CONTRADICTION_PAIRS: tuple[tuple[str, str], ...] = (
    ("zero downtime", "instant rollback of committed ledger"),
    ("no maintenance window", "rollback of committed ledger"),
    ("irreversible", "instant rollback"),
    ("99.999%", "no degraded"),
    ("no degraded or cached fallback", "canary"),
    ("no degraded or cached fallback", "rollback"),
    ("zero false-positive", "no human-in-the-loop"),
    ("no human-in-the-loop escalation", "dry-run mode"),
    ("no oracle", "equivalence"),
    ("no failure detectors", "consensus"),
)

IMPOSSIBILITY_SCORE_CAP = 6.4


def detect_constraint_contradictions(
    constraints: ExtractedConstraints,
    candidate: SolutionCandidate,
) -> list[str]:
    """Detect explicit contradictions between constraints and a candidate's plan."""
    base_haystack = " ".join(
        [
            constraints.objective or "",
            *(constraints.technical_limits or []),
        ]
    ).lower()
    cand_haystack = " ".join(
        [
            candidate.title or "",
            candidate.summary or "",
            candidate.first_experiment or "",
            *(candidate.assumptions or []),
            *(candidate.trade_offs or []),
        ]
    ).lower()
    combined = f"{base_haystack} {cand_haystack}"

    hits: list[str] = []
    for left, right in CONTRADICTION_PAIRS:
        if left in combined and right in combined:
            hits.append(f"{left} <-> {right}")
    return hits


def _scale_score_to_ceiling(score: CandidateScore, ceiling: float) -> CandidateScore:
    """Scale the four rubric dimensions down so CandidateScore.overall <= ceiling."""
    current = score.overall
    if current <= ceiling or current <= 0.0:
        return score
    ratio = ceiling / current
    return CandidateScore(
        feasibility=round(max(0.0, min(10.0, score.feasibility * ratio)), 2),
        cost_effort=round(max(0.0, min(10.0, score.cost_effort * ratio)), 2),
        time_to_impact=round(max(0.0, min(10.0, score.time_to_impact * ratio)), 2),
        real_world_risk=round(max(0.0, min(10.0, score.real_world_risk * ratio)), 2),
    )


def _apply_impossibility_penalty(
    score: CandidateScore,
    contradictions: list[str],
) -> CandidateScore:
    """Penalize feasibility/risk and cap overall when hard constraints conflict."""
    if not contradictions:
        return score
    penalty_points = min(4.0, 1.5 + 0.75 * len(contradictions))
    delta = -penalty_points * 2.0
    adjusted = CandidateScore(
        feasibility=round(max(0.0, min(10.0, score.feasibility + delta * 0.5)), 2),
        cost_effort=score.cost_effort,
        time_to_impact=score.time_to_impact,
        real_world_risk=round(max(0.0, min(10.0, score.real_world_risk + delta * 0.5)), 2),
    )
    return _scale_score_to_ceiling(adjusted, IMPOSSIBILITY_SCORE_CAP)


def sanitize_candidates_for_judge(
    candidates: list[SolutionCandidate],
) -> list[dict[str, Any]]:
    """Strip scores and any non-allowlisted attributes before calling the Judge."""
    sanitized: list[dict[str, Any]] = []
    for candidate in candidates:
        raw = candidate.model_dump()
        sanitized.append({key: raw[key] for key in ALLOWED_CANDIDATE_FIELDS})
    return sanitized


def _strip_json_fences(raw_text: str) -> str:
    """Strip optional Markdown code fences around JSON payloads."""
    text = raw_text.strip()
    match = re.match(r"^```(?:json)?\s*([\s\S]*?)\s*```$", text, flags=re.IGNORECASE)
    return match.group(1).strip() if match else text


def _normalize_score_value(value: Any) -> Any:
    """Clamp numeric rubric scores into [0.0, 10.0] while preserving non-numeric errors."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return value
    numeric = float(value)
    if numeric > 10.0:
        numeric = numeric / 10.0 if numeric <= 100.0 else 10.0
    return max(0.0, min(10.0, numeric))


def _normalize_score_entry(candidate_id: Any, raw_score: Any) -> dict[str, Any]:
    """Normalize a single judge score object before CandidateScore validation."""
    if not isinstance(raw_score, dict):
        raise TypeError(f"Score for candidate '{candidate_id}' must be an object.")
    normalized = dict(raw_score)
    for field_name in _SCORE_FIELDS:
        if field_name in normalized:
            normalized[field_name] = _normalize_score_value(normalized[field_name])
    return normalized


def _weakest_dimension(score: CandidateScore) -> tuple[str, float]:
    dimensions = (
        ("feasibility", score.feasibility),
        ("cost_effort", score.cost_effort),
        ("time_to_impact", score.time_to_impact),
        ("real_world_risk", score.real_world_risk),
    )
    return min(dimensions, key=lambda item: item[1])


def _apply_verification_penalty(
    score: CandidateScore,
    outcome: VerificationOutcome,
    verifier: LiveVerifierTool,
) -> CandidateScore:
    """Apply an MCP verification penalty without inventing ungrounded boosts."""
    if outcome.confidence_penalty <= 0.0:
        return score
    penalized_overall = verifier.apply_penalty(score.overall, outcome)
    delta = penalized_overall - score.overall
    if delta >= 0.0:
        return score
    scale = delta * 2.0
    feasibility = max(0.0, min(10.0, round(score.feasibility + scale * 0.5, 2)))
    real_world_risk = max(0.0, min(10.0, round(score.real_world_risk + scale * 0.5, 2)))
    updated = CandidateScore(
        feasibility=feasibility,
        cost_effort=score.cost_effort,
        time_to_impact=score.time_to_impact,
        real_world_risk=real_world_risk,
    )
    if updated.overall <= penalized_overall:
        return updated
    adjustment = (penalized_overall - updated.overall) * 4.0
    return CandidateScore(
        feasibility=updated.feasibility,
        cost_effort=updated.cost_effort,
        time_to_impact=updated.time_to_impact,
        real_world_risk=max(0.0, min(10.0, round(updated.real_world_risk + adjustment, 2))),
    )


@dataclass(frozen=True)
class JudgementResult:
    """Scored candidates, passing shortlist, and feedback for any rejected candidates."""

    scored_candidates: list[SolutionCandidate]
    passing_candidates: list[SolutionCandidate]
    rejection_feedback: list[str]
    cost_usd: Decimal = Decimal("0.00")
    verification_outcomes: dict[str, VerificationOutcome] = field(default_factory=dict)


def _build_mock_scores(
    sanitized: list[dict[str, Any]],
) -> dict[str, CandidateScore]:
    """Deterministic scoring rubric used only in zero-cost mock mode."""
    by_category: dict[str, tuple[float, float, float, float]] = {
        "conventional": (8.5, 8.0, 8.0, 8.5),
        "low_cost": (9.0, 9.5, 8.5, 8.5),
        "automated": (8.5, 8.0, 8.0, 8.0),
        "unconventional": (6.5, 7.5, 6.0, 6.0),
    }
    scores: dict[str, CandidateScore] = {}
    for idx, item in enumerate(sanitized):
        cat = item["category"]
        f, c, t, r = by_category.get(cat, (7.0, 7.0, 7.0, 7.0))
        bump = 0.2 if idx % 3 == 0 else 0.0
        scores[item["id"]] = CandidateScore(
            feasibility=min(10.0, f + bump),
            cost_effort=min(10.0, c),
            time_to_impact=min(10.0, t),
            real_world_risk=min(10.0, r),
        )
    return scores


class RealityCheckJudge:
    """Evaluates candidates in an isolated context with zero Generator CoT visibility."""

    def __init__(
        self,
        router: LLMRouter,
        *,
        min_score_threshold: float = 8.0,
        verifier: LiveVerifierTool | None = None,
        verification_tool_name: str | None = None,
    ) -> None:
        self.router = router
        self.min_score_threshold = min_score_threshold
        self.verifier = verifier
        self.verification_tool_name = verification_tool_name

    async def evaluate(
        self,
        constraints: ExtractedConstraints,
        candidates: list[SolutionCandidate],
        *,
        run_id: str,
        guardrails: GuardrailEngine,
        attempt: int = 1,
    ) -> JudgementResult:
        sanitized = sanitize_candidates_for_judge(candidates)
        system_prompt = (
            "You are an independent Reality-Check Judge. Score each candidate strictly on a "
            "0.0 to 10.0 scale (never 0-100) against the constraints. Higher always means better "
            "across all four fields because overall is their arithmetic mean: "
            "feasibility (execution practicality), cost_effort (budget & engineering efficiency), "
            "time_to_impact (speed to measurable result), and real_world_risk (safety & "
            "resilience rating where 10.0 = low blast radius with rollback/snapshots, and "
            "0.0 = destructive/unrecoverable risk). Penalize candidates that violate hard "
            "constraints or rely on contradictions, even if they mention canary or rollback terms. "
            "Respond with JSON key 'scores' mapping candidate id to those four numeric fields."
        )
        user_payload = {
            "constraints": constraints.model_dump(),
            "candidates": sanitized,
        }
        request = LLMRequest(
            role="judge",
            system_prompt=system_prompt,
            user_prompt=json.dumps(user_payload, ensure_ascii=False),
            response_format="json",
            metadata={"run_id": run_id, "attempt": attempt},
        )

        response = await self.router.complete(request)
        guardrails.check_and_record_cost(run_id, response.cost_usd)

        if response.provider == "mock" and response.model == "mock-deterministic-v1":
            score_map = _build_mock_scores(sanitized)
        else:
            try:
                parsed = json.loads(_strip_json_fences(response.text))
                raw_scores = parsed["scores"]
                if not isinstance(raw_scores, dict):
                    raise TypeError("'scores' must be an object mapping candidate id to scores.")
                score_map = {
                    str(cid): CandidateScore.model_validate(
                        _normalize_score_entry(cid, vals)
                    )
                    for cid, vals in raw_scores.items()
                }
            except Exception as exc:
                raise ProviderCallError(
                    f"Judge returned invalid scoring payload: {exc}"
                ) from exc

        verification_outcomes: dict[str, VerificationOutcome] = {}
        if self.verifier is not None and self.verification_tool_name:
            for candidate in candidates:
                score = score_map.get(candidate.id)
                if score is None:
                    raise ProviderCallError(
                        f"Judge omitted score for candidate '{candidate.id}'."
                    )
                outcome = await self.verifier.verify_claim(
                    self.verification_tool_name,
                    f"{candidate.title}: {candidate.first_experiment}",
                    payload={
                        "category": candidate.category,
                        "domain": constraints.domain,
                        "run_id": run_id,
                    },
                )
                verification_outcomes[candidate.id] = outcome
                score_map[candidate.id] = _apply_verification_penalty(
                    score,
                    outcome,
                    self.verifier,
                )

        scored: list[SolutionCandidate] = []
        passing: list[SolutionCandidate] = []
        feedback: list[str] = []

        for candidate in candidates:
            score = score_map.get(candidate.id)
            if score is None:
                raise ProviderCallError(f"Judge omitted score for candidate '{candidate.id}'.")
            contradictions = detect_constraint_contradictions(constraints, candidate)
            if contradictions:
                score = _apply_impossibility_penalty(score, contradictions)
            updated = candidate.model_copy(update={"score": score})
            scored.append(updated)
            if score.overall >= self.min_score_threshold:
                passing.append(updated)
            else:
                weak_name, weak_val = _weakest_dimension(score)
                outcome = verification_outcomes.get(candidate.id)
                verify_note = (
                    f" [mcp:{outcome.status} penalty={outcome.confidence_penalty:.2f}]"
                    if outcome is not None and not outcome.verified
                    else ""
                )
                contradiction_note = (
                    f" [contradictions: {', '.join(contradictions)}]"
                    if contradictions
                    else ""
                )
                feedback.append(
                    f"Rejected '{updated.title}' ({updated.category}): "
                    f"score {score.overall:.2f} < {self.min_score_threshold:.1f} "
                    f"(weakest: {weak_name}={weak_val:.1f}){verify_note}{contradiction_note}."
                )

        scored.sort(key=lambda c: (-c.score.overall, c.id))  # type: ignore[union-attr]
        passing.sort(key=lambda c: (-c.score.overall, c.id))  # type: ignore[union-attr]

        return JudgementResult(
            scored_candidates=scored,
            passing_candidates=passing,
            rejection_feedback=feedback,
            cost_usd=response.cost_usd,
            verification_outcomes=verification_outcomes,
        )