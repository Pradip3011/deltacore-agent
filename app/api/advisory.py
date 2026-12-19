"""HTTP routes: POST /v1/advisory, /v1/feedback, /v1/actions/propose, /v1/approve/{id}."""

from __future__ import annotations

from fastapi import APIRouter, Request

from app.config import Settings
from app.core.approval_gate import ApprovalGate
from app.core.guardrails import GuardrailEngine
from app.core.llm_router import LLMRouter
from app.memory.db import DeltaCoreDB
from app.memory.rule_revision import RuleRevisor
from app.memory.state_graph import SymbolicStateGraph
from app.pipeline.orchestrator import AdvisoryOrchestrator
from app.schemas import (
    ActionProposalRequest,
    ActionProposalResponse,
    AdvisoryRequest,
    AdvisoryResponse,
    ApprovalRequest,
    ApprovalResponse,
    FeedbackRequest,
    FeedbackResponse,
)

router = APIRouter(prefix="/v1", tags=["advisory"])


@router.post("/advisory", response_model=AdvisoryResponse)
async def create_advisory(payload: AdvisoryRequest, request: Request) -> AdvisoryResponse:
    # Pydantic validation above rejects invalid requests with HTTP 422 before reaching here.
    active_cfg: Settings = request.app.state.settings
    active_cfg.assert_provider_ready()

    guardrails: GuardrailEngine = request.app.state.guardrails
    llm_router: LLMRouter = request.app.state.llm_router
    db: DeltaCoreDB = request.app.state.db
    state_graph: SymbolicStateGraph = request.app.state.state_graph

    transferred_rules = state_graph.format_brief_for_prompt(payload.domain)
    orchestrator = AdvisoryOrchestrator(
        router=llm_router,
        guardrails=guardrails,
        max_retries=active_cfg.max_patch_retries,
    )
    response = await orchestrator.run(payload)

    for candidate in response.top_solutions:
        db.record_hypothesis(
            run_id=response.run_id,
            domain=payload.domain,
            summary=candidate.summary,
            category=candidate.category,
            score=candidate.score.overall if candidate.score is not None else None,
            status="shortlisted",
            metadata={"candidate_id": candidate.id, "title": candidate.title},
        )
    db.log_audit(
        "advisory_completed",
        {
            "run_id": response.run_id,
            "domain": payload.domain,
            "status": response.status,
            "transferred_rule_count": len(transferred_rules),
        },
        run_id=response.run_id,
        session_id=payload.session_id,
    )
    response.diagnostics["transferred_rules"] = transferred_rules
    return response


@router.post("/feedback", response_model=FeedbackResponse)
async def submit_feedback(payload: FeedbackRequest, request: Request) -> FeedbackResponse:
    revisor: RuleRevisor = request.app.state.rule_revisor
    result = revisor.apply_feedback(
        payload.rule_id,
        outcome=payload.outcome,
        reason=payload.reason,
        run_id=payload.run_id,
    )
    return FeedbackResponse(
        rule_id=result.rule_id,
        previous_status=result.previous_status,
        new_status=result.new_status,
        previous_confidence=result.previous_confidence,
        new_confidence=result.new_confidence,
        success_count=result.success_count,
        failure_count=result.failure_count,
    )


@router.post("/actions/propose", response_model=ActionProposalResponse)
async def propose_action(
    payload: ActionProposalRequest,
    request: Request,
) -> ActionProposalResponse:
    gate: ApprovalGate = request.app.state.approval_gate
    proposal = gate.propose_write_action(
        action_type=payload.action_type,
        description=payload.description,
        target=payload.target,
        run_id=payload.run_id,
    )
    return ActionProposalResponse(
        action_id=proposal.action_id,
        action_type=proposal.action_type,
        description=proposal.description,
        status=proposal.status,
        approval_token=proposal.approval_token,
    )


@router.post("/approve/{action_id}", response_model=ApprovalResponse)
async def approve_action(
    action_id: str,
    payload: ApprovalRequest,
    request: Request,
) -> ApprovalResponse:
    gate: ApprovalGate = request.app.state.approval_gate
    decision = gate.decide_action(
        action_id,
        approval_token=payload.approval_token,
        decision=payload.decision,
        actor=payload.actor,
    )
    return ApprovalResponse(
        action_id=decision.action_id,
        status=decision.status,
        approved_by=decision.approved_by,
        decided_at=decision.decided_at,
    )