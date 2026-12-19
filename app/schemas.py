"""Pydantic v2 request/response schemas (strict HTTP 422 validation before any LLM call)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, computed_field, field_validator

SolutionCategory = Literal["conventional", "low_cost", "automated", "unconventional"]
GridAction = Literal["UP", "DOWN", "LEFT", "RIGHT"]


class AdvisoryRequest(BaseModel):
    """Incoming problem payload validated before any provider or billing call."""

    model_config = ConfigDict(str_strip_whitespace=True)

    domain: str = Field(..., min_length=1, max_length=120)
    objective: str = Field(..., min_length=1, max_length=2000)
    budget: float = Field(..., ge=0, allow_inf_nan=False, description="Budget in USD (>= 0).")
    timeline: str = Field(..., min_length=1, max_length=120)
    geography: str = Field(default="Global", min_length=1, max_length=120)
    technical_limits: list[str] = Field(default_factory=list)
    session_id: str | None = Field(default=None, min_length=1, max_length=128)

    @field_validator("technical_limits")
    @classmethod
    def validate_technical_limits(cls, items: list[str]) -> list[str]:
        cleaned: list[str] = []
        for item in items:
            value = item.strip()
            if not value:
                raise ValueError("technical_limits entries cannot be blank.")
            cleaned.append(value)
        return cleaned


class CandidateScore(BaseModel):
    """Rubric scores assigned by the isolated Reality-Check Judge (0 to 10)."""

    model_config = ConfigDict(ser_json_inf_nan="constants")

    feasibility: float = Field(..., ge=0, le=10, allow_inf_nan=False)
    cost_effort: float = Field(..., ge=0, le=10, allow_inf_nan=False)
    time_to_impact: float = Field(..., ge=0, le=10, allow_inf_nan=False)
    real_world_risk: float = Field(..., ge=0, le=10, allow_inf_nan=False)

    @computed_field(return_type=float)
    @property
    def overall(self) -> float:
        total = self.feasibility + self.cost_effort + self.time_to_impact + self.real_world_risk
        return round(total / 4.0, 2)


class SolutionCandidate(BaseModel):
    """Single candidate solution inside the 10-to-3 advisory pipeline."""

    id: str = Field(..., min_length=1)
    title: str = Field(..., min_length=1)
    category: SolutionCategory
    summary: str = Field(..., min_length=1)
    assumptions: list[str] = Field(default_factory=list)
    trade_offs: list[str] = Field(default_factory=list)
    first_experiment: str = Field(..., min_length=1)
    score: CandidateScore | None = None


class AdvisoryResponse(BaseModel):
    """Response payload returned by POST /v1/advisory."""

    run_id: str
    status: Literal["completed", "partial_fallback", "scaffold_ready"]
    top_solutions: list[SolutionCandidate] = Field(default_factory=list, max_length=3)
    total_cost_usd: float = Field(default=0.0, ge=0, allow_inf_nan=False)
    retries_used: int = Field(default=0, ge=0)
    fallback_used: bool = False
    diagnostics: dict[str, Any] = Field(default_factory=dict)


class FeedbackRequest(BaseModel):
    """Outcome feedback payload applied to revise a symbolic rule."""

    model_config = ConfigDict(str_strip_whitespace=True)

    rule_id: str = Field(..., min_length=1, max_length=128)
    outcome: Literal["success", "failure"]
    reason: str = Field(default="", max_length=1000)
    run_id: str | None = Field(default=None, min_length=1, max_length=128)
    evidence_ids: list[str] = Field(default_factory=list)

    @field_validator("evidence_ids")
    @classmethod
    def validate_evidence_ids(cls, items: list[str]) -> list[str]:
        cleaned: list[str] = []
        for item in items:
            value = item.strip()
            if value:
                cleaned.append(value)
        return cleaned


class FeedbackResponse(BaseModel):
    """Updated symbolic rule state returned by POST /v1/feedback."""

    rule_id: str
    previous_status: str
    new_status: str
    previous_confidence: float
    new_confidence: float
    success_count: int
    failure_count: int
    regime_signature: str = "global"


class ActionProposalRequest(BaseModel):
    """Request to queue an irreversible write action behind HITL approval."""

    model_config = ConfigDict(str_strip_whitespace=True)

    action_type: str = Field(..., min_length=1, max_length=120)
    description: str = Field(..., min_length=1, max_length=1000)
    target: dict[str, Any] = Field(default_factory=dict)
    run_id: str | None = Field(default=None, min_length=1, max_length=128)


class ActionProposalResponse(BaseModel):
    """Queued HITL action response containing the single-use approval token once."""

    action_id: str
    action_type: str
    description: str
    status: str
    approval_token: str


class ApprovalRequest(BaseModel):
    """Human decision payload for POST /v1/approve/{action_id}."""

    model_config = ConfigDict(str_strip_whitespace=True)

    approval_token: str = Field(..., min_length=1, max_length=256)
    decision: Literal["approve", "reject"] = "approve"
    actor: str = Field(..., min_length=1, max_length=120)


class ApprovalResponse(BaseModel):
    """Recorded decision returned by POST /v1/approve/{action_id}."""

    action_id: str
    status: str
    approved_by: str
    decided_at: str


class EWMStepRequest(BaseModel):
    """Discrete action submitted to POST /v1/ewm/step."""

    action: GridAction


class EWMStepResponse(BaseModel):
    """Outcome of stepping the Executable World Model prediction-error loop."""

    action: str
    predicted_state: dict[str, Any]
    actual_state: dict[str, Any]
    prediction_matched: bool
    patched: bool
    patch_attempts: int
    mdl_refactored: bool
    model_version: int
    model_path: str
    transition_count: int
    goal_reached: bool
    diagnostics: dict[str, Any] = Field(default_factory=dict)


class EWMStateResponse(BaseModel):
    """Current snapshot of the EWM environment and persisted transition store."""

    env_id: str
    model_version: int
    model_path: str
    current_state: dict[str, Any]
    transition_count: int
    goal_reached: bool


class HealthResponse(BaseModel):
    """Non-sensitive service health payload."""

    status: Literal["ok"] = "ok"
    env: str
    provider: str


class ErrorResponse(BaseModel):
    """Consistent error envelope with zero secrets or tracebacks."""

    error: str
    code: str
    diagnostics: dict[str, Any] = Field(default_factory=dict)