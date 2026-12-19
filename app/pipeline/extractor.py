"""Extracts domain, objective, and hard constraints from incoming problem payloads."""

from __future__ import annotations

from pydantic import BaseModel, Field

from app.schemas import AdvisoryRequest


class ExtractedConstraints(BaseModel):
    """Normalized, immutable constraint brief shared across Generator and Judge."""

    domain: str
    objective: str
    budget_usd: float = Field(..., ge=0)
    timeline: str
    geography: str
    technical_limits: list[str] = Field(default_factory=list)
    hard_constraints: list[str] = Field(default_factory=list)


class ConstraintExtractor:
    """Deterministic constraint extractor (zero LLM spend in Phase 1)."""

    def extract(self, payload: AdvisoryRequest) -> ExtractedConstraints:
        hard_constraints: list[str] = [
            f"Domain: {payload.domain}",
            f"Budget ceiling: USD {payload.budget:.2f}",
            f"Timeline: {payload.timeline}",
            f"Geography: {payload.geography}",
        ]
        for limit in payload.technical_limits:
            hard_constraints.append(f"Technical limit: {limit}")

        return ExtractedConstraints(
            domain=payload.domain,
            objective=payload.objective,
            budget_usd=payload.budget,
            timeline=payload.timeline,
            geography=payload.geography,
            technical_limits=list(payload.technical_limits),
            hard_constraints=hard_constraints,
        )