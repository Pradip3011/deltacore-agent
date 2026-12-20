"""Extracts domain, objective, and hard constraints from incoming problem payloads."""

from __future__ import annotations

import math

from pydantic import BaseModel, ConfigDict, Field

from app.memory.db import compute_regime_signature
from app.schemas import AdvisoryRequest


class ExtractedConstraints(BaseModel):
    """Normalized, immutable constraint brief shared across Generator and Judge."""

    model_config = ConfigDict(frozen=True)

    domain: str
    objective: str
    budget_usd: float = Field(..., ge=0)
    timeline: str
    geography: str
    regime_signature: str = "global"
    technical_limits: list[str] = Field(default_factory=list)
    hard_constraints: list[str] = Field(default_factory=list)


class ConstraintExtractor:
    """Deterministic constraint extractor (zero LLM spend in Phase 1)."""

    def extract(self, payload: AdvisoryRequest) -> ExtractedConstraints:
        budget = float(payload.budget)
        if not math.isfinite(budget) or budget < 0:
            raise ValueError("budget must be a finite non-negative number.")

        domain = payload.domain.strip()
        objective = payload.objective.strip()
        timeline = payload.timeline.strip()
        geography = payload.geography.strip()

        normalized_limits: list[str] = []
        seen_limits: set[str] = set()
        for limit in payload.technical_limits:
            cleaned = limit.strip()
            if not cleaned:
                continue
            key = cleaned.lower()
            if key in seen_limits:
                continue
            seen_limits.add(key)
            normalized_limits.append(cleaned)

        regime_signature = compute_regime_signature(normalized_limits)

        hard_constraints: list[str] = [
            f"Domain: {domain}",
            f"Budget ceiling: USD {budget:.2f}",
            f"Timeline: {timeline}",
            f"Geography: {geography}",
            f"Regime signature: {regime_signature}",
        ]
        for limit in normalized_limits:
            hard_constraints.append(f"Technical limit: {limit}")

        return ExtractedConstraints(
            domain=domain,
            objective=objective,
            budget_usd=budget,
            timeline=timeline,
            geography=geography,
            regime_signature=regime_signature,
            technical_limits=normalized_limits,
            hard_constraints=hard_constraints,
        )