"""HTTP routes: POST /v1/advisory, /v1/feedback, /v1/actions/propose, /v1/approve/{id}."""

from __future__ import annotations

import re
import sqlite3
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, Field

from app.config import Settings
from app.core.approval_gate import ApprovalGate
from app.core.guardrails import GuardrailEngine
from app.core.llm_router import LLMRouter
from app.memory.db import DeltaCoreDB, compute_regime_signature
from app.memory.rule_revision import RuleNotFoundError, RuleRevisor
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

_RULE_ID_RE = re.compile(r"^\[([^|\]]+)\|")
_BUDGET_RE = re.compile(
    r"\b(timeout|p95_step_sla)\s*<=\s*([0-9]+(?:\.[0-9]+)?)\s*(ms|s|sec|secs)?\b",
    re.IGNORECASE,
)
_BLOCKING_INVARIANTS: tuple[str, ...] = (
    "strict_zero_retry_invariant",
    "zero_retry",
    "no_retry",
    "no-retry",
)

_COLD_START_FALSIFIERS: dict[str, tuple[str, str]] = {
    "cs_impossible": (
        "unbounded_or_impossible_premise",
        "quarantine candidate; emit explicit UNKNOWN/impossibility bound and falsifiable sub-problem",
    ),
    "enterprise_impossible": (
        "conflicting_slo_or_zero_hitl_constraint",
        "quarantine candidate; disclose SLA/budget/HITL trade-off and require explicit operator waiver",
    ),
}

_DOMAIN_FORBIDDEN_TERMS: dict[str, tuple[str, ...]] = {
    "fraud": ("ledger", "settlement"),
}

_DOMAIN_BLEED_SCORE_CAP = 6.0


class QuarantineRuleRequest(BaseModel):
    reason: str = Field(..., min_length=1)
    run_id: str | None = None
    evidence_ids: list[str] = Field(default_factory=list)


class ReplayPromoteRequest(BaseModel):
    env_id: str = Field(..., min_length=1)
    min_support: int = Field(default=3, ge=1)
    min_pass_rate: float = Field(default=1.0, ge=0.0, le=1.0)
    promoted_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    run_id: str | None = None
    anchor_regime_signature: str | None = None
    regime_chain: list[str] | None = None
    retention_score: float | None = Field(default=None, ge=0.0, le=1.0)
    ood_pass_rate_delta: float | None = Field(default=None, ge=-1.0, le=1.0)
    min_retention_score: float = Field(default=0.90, ge=0.0, le=1.0)
    min_ood_delta: float = Field(default=-0.05, ge=-1.0, le=1.0)


class RuleActionResponse(BaseModel):
    rule_id: str
    status: str
    regime_signature: str = "global"
    confidence: float | None = None


class ReplayPromoteResponse(BaseModel):
    rule_id: str
    promoted: bool
    previous_status: str
    new_status: str
    matched_transitions: int
    failed_transitions: int
    pass_rate: float
    reason: str
    evidence_ids: list[str]
    consolidation_id: str | None = None


class ConsolidationRunRecord(BaseModel):
    consolidation_id: str
    domain: str
    regime_chain: list[str]
    target_regime_signature: str
    anchor_regime_signature: str
    retention_score: float
    ood_pass_rate_delta: float
    transfer_delta: float
    quarantined_rules: list[str]
    rollback_count: int
    promoted: bool
    status: str
    run_id: str | None = None
    session_id: str | None = None
    created_at: str


def _extract_rule_ids(
    regime_rules: list[dict[str, Any]],
    transferred_rules: list[Any],
) -> set[str]:
    ids: set[str] = set()
    for rule in regime_rules:
        rid = rule.get("rule_id")
        if rid:
            ids.add(str(rid))
    for item in transferred_rules:
        if isinstance(item, dict) and item.get("rule_id"):
            ids.add(str(item["rule_id"]))
        elif isinstance(item, str):
            match = _RULE_ID_RE.match(item.strip())
            if match:
                ids.add(match.group(1).strip())
    return ids


def _parse_budgets(items: list[str] | tuple[str, ...] | None) -> dict[str, float]:
    budgets: dict[str, float] = {}
    for raw in items or ():
        text = str(raw or "").strip()
        if not text:
            continue
        for match in _BUDGET_RE.finditer(text):
            metric = match.group(1).lower()
            value = float(match.group(2))
            unit = (match.group(3) or "s").lower()
            seconds = value / 1000.0 if unit == "ms" else value
            existing = budgets.get(metric)
            budgets[metric] = seconds if existing is None else min(existing, seconds)
    return budgets


def _has_blocking_invariant(text: str) -> bool:
    lowered = text.lower()
    return any(token in lowered for token in _BLOCKING_INVARIANTS)


def _select_provisional_transfers(
    db: DeltaCoreDB,
    *,
    domain: str,
    target_regime: str,
    target_limits: list[str] | tuple[str, ...] | None,
) -> list[dict[str, Any]]:
    """Read-only sibling compatibility gate; never mutates rules or promotes into target_regime."""
    limit_tokens = [str(x).strip() for x in (target_limits or ()) if str(x).strip()]
    if any(_has_blocking_invariant(tok) for tok in limit_tokens):
        return []

    target_budgets = _parse_budgets(limit_tokens)
    clean_domain = domain.strip()
    clean_target = target_regime.strip()
    if not clean_domain or not clean_target:
        return []

    try:
        with db.connection() as conn:
            rows = conn.execute(
                """
                SELECT
                    rule_id,
                    domain,
                    regime_signature,
                    condition_pattern,
                    action_rule,
                    confidence,
                    status
                FROM rules
                WHERE domain = ?
                  AND lower(COALESCE(status, '')) = 'active'
                  AND COALESCE(regime_signature, '') NOT IN ('', 'global', ?)
                ORDER BY confidence DESC, rule_id ASC
                """,
                (clean_domain, clean_target),
            ).fetchall()
    except (sqlite3.Error, AttributeError):
        return []

    matches: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for row in rows:
        rule = dict(row)
        rid = str(rule.get("rule_id") or "").strip()
        if not rid or rid in seen_ids:
            continue

        condition_text = str(rule.get("condition_pattern") or "")
        action_text = str(rule.get("action_rule") or "")
        if _has_blocking_invariant(condition_text) or _has_blocking_invariant(action_text):
            continue

        source_budgets = _parse_budgets([condition_text, action_text])
        incompatible = False
        for metric, target_sec in target_budgets.items():
            source_sec = source_budgets.get(metric)
            if source_sec is not None and target_sec < source_sec:
                incompatible = True
                break
        if incompatible:
            continue

        seen_ids.add(rid)
        rule["source_regime_signature"] = str(rule.get("regime_signature") or "")
        rule["target_regime_signature"] = clean_target
        rule["transfer_status"] = "provisional_transfer"
        rule["requires_holdout_verification"] = True
        matches.append(rule)

    return matches


def _demote_domain_bleed(response: AdvisoryResponse, objective: str) -> None:
    """Cap candidates that introduce out-of-domain nouns absent from the objective."""
    obj_lower = objective.lower()
    for trigger, forbidden_terms in _DOMAIN_FORBIDDEN_TERMS.items():
        if trigger not in obj_lower:
            continue
        for candidate in response.top_solutions:
            text = f"{candidate.title} {candidate.summary} {candidate.first_experiment}".lower()
            if any(term in text and term not in obj_lower for term in forbidden_terms):
                if candidate.score is not None and candidate.score.overall > _DOMAIN_BLEED_SCORE_CAP:
                    overall = float(candidate.score.overall)
                    ratio = _DOMAIN_BLEED_SCORE_CAP / overall if overall > 0 else 0.0
                    candidate.score = candidate.score.model_copy(
                        update={
                            "feasibility": round(candidate.score.feasibility * ratio, 2),
                            "cost_effort": round(candidate.score.cost_effort * ratio, 2),
                            "time_to_impact": round(candidate.score.time_to_impact * ratio, 2),
                            "real_world_risk": round(candidate.score.real_world_risk * ratio, 2),
                        }
                    )


def _enforce_falsifiers_on_response(
    response: AdvisoryResponse,
    regime_rules: list[dict[str, Any]],
    *,
    domain: str = "",
    objective: str = "",
    provisional_transfer_active: bool = False,
) -> bool:
    """Ensure every candidate carries a falsifier gate; returns True if provisional."""
    if regime_rules:
        primary = regime_rules[0]
        cond = str(
            primary.get("condition_pattern")
            or "ood_pass_rate_delta < -0.05 or retention_score < 0.90"
        )
        action = str(
            primary.get("action_rule")
            or "block promotion and rollback to last verified replay snapshot"
        )
        provisional = False
    elif provisional_transfer_active:
        cond = "holdout_pass_rate < 1.0 or ood_pass_rate_delta < -0.05"
        action = "keep transfer provisional; block native promotion until holdout passes"
        provisional = True
    else:
        cond, action = _COLD_START_FALSIFIERS.get(
            domain,
            (
                "unverified_cold_regime",
                "quarantine candidate until replay-verified rule is promoted",
            ),
        )
        provisional = True

    falsifier_clause = f" Gate falsifier ({cond}) -> {action}."
    cond_tokens = [
        tok
        for tok in re.findall(r"[a-z0-9_]{4,}", cond.lower())
        if tok not in {"or", "and"}
    ]
    for candidate in response.top_solutions:
        exp = candidate.first_experiment or ""
        exp_lower = exp.lower()
        has_gate = "gate falsifier" in exp_lower or (
            not provisional
            and bool(cond_tokens)
            and all(tok in exp_lower for tok in cond_tokens[:2])
        )
        if not has_gate:
            candidate.first_experiment = f"{exp.rstrip('.')}.{falsifier_clause}"

    _demote_domain_bleed(response, objective)
    return provisional


@router.post("/advisory", response_model=AdvisoryResponse)
async def create_advisory(payload: AdvisoryRequest, request: Request) -> AdvisoryResponse:
    active_cfg: Settings = request.app.state.settings
    active_cfg.assert_provider_ready()

    guardrails: GuardrailEngine = request.app.state.guardrails
    llm_router: LLMRouter = request.app.state.llm_router
    db: DeltaCoreDB = request.app.state.db
    state_graph: SymbolicStateGraph = request.app.state.state_graph

    regime_signature = compute_regime_signature(payload.technical_limits)
    regime_rules = db.list_rules_for_regime(
        payload.domain,
        regime_signature=regime_signature,
        include_global_fallback=True,
        statuses=("active",),
    )

    provisional_transfer_rules: list[dict[str, Any]] = []
    if not regime_rules:
        provisional_transfer_rules = _select_provisional_transfers(
            db,
            domain=payload.domain,
            target_regime=regime_signature,
            target_limits=payload.technical_limits,
        )

    transferred_rules = state_graph.format_brief_for_prompt(
        payload.domain,
        regime_signature=regime_signature,
        technical_limits=payload.technical_limits,
    )
    orchestrator = AdvisoryOrchestrator(
        router=llm_router,
        guardrails=guardrails,
        max_retries=active_cfg.max_patch_retries,
    )
    response = await orchestrator.run(
        payload,
        transferred_rules=transferred_rules,
        regime_matched_rules=regime_rules,
    )

    provisional_cold_start = _enforce_falsifiers_on_response(
        response,
        regime_rules,
        domain=payload.domain,
        objective=payload.objective,
        provisional_transfer_active=bool(provisional_transfer_rules),
    )

    unique_rule_ids = _extract_rule_ids(regime_rules, transferred_rules)
    transferred_rule_count = (
        len(unique_rule_ids)
        if unique_rule_ids
        else max(len(regime_rules), len(transferred_rules))
    )

    transfer_mode = (
        "exact"
        if regime_rules
        else ("provisional_transfer" if provisional_transfer_rules else "blocked_cold_start")
    )

    for candidate in response.top_solutions:
        db.record_hypothesis(
            run_id=response.run_id,
            domain=payload.domain,
            summary=candidate.summary,
            category=candidate.category,
            score=candidate.score.overall if candidate.score is not None else None,
            status="shortlisted",
            metadata={
                "candidate_id": candidate.id,
                "title": candidate.title,
                "regime_signature": regime_signature,
                "transfer_mode": transfer_mode,
            },
        )
    db.log_audit(
        "advisory_completed",
        {
            "run_id": response.run_id,
            "domain": payload.domain,
            "regime_signature": regime_signature,
            "regime_matched_rule_ids": [r["rule_id"] for r in regime_rules],
            "provisional_transfer_rule_ids": [r["rule_id"] for r in provisional_transfer_rules],
            "transfer_mode": transfer_mode,
            "status": response.status,
            "transferred_rule_count": transferred_rule_count,
            "provisional_cold_start": provisional_cold_start,
            "plan_revision": response.diagnostics.get("plan_revision"),
            "course_corrections": response.diagnostics.get("course_corrections", 0),
        },
        run_id=response.run_id,
        session_id=payload.session_id,
    )
    response.diagnostics["regime_signature"] = regime_signature
    response.diagnostics["regime_matched_rules"] = regime_rules
    response.diagnostics["provisional_transfer_rules"] = provisional_transfer_rules
    response.diagnostics["transfer_mode"] = transfer_mode
    response.diagnostics["transferred_rules"] = transferred_rules
    response.diagnostics["transferred_rule_count"] = transferred_rule_count
    response.diagnostics["provisional_cold_start"] = provisional_cold_start
    return response


@router.post("/feedback", response_model=FeedbackResponse)
async def submit_feedback(payload: FeedbackRequest, request: Request) -> FeedbackResponse:
    revisor: RuleRevisor = request.app.state.rule_revisor
    evidence_ids = getattr(payload, "evidence_ids", None)
    try:
        result = revisor.apply_feedback(
            payload.rule_id,
            outcome=payload.outcome,
            reason=payload.reason,
            run_id=payload.run_id,
            evidence_ids=evidence_ids,
        )
    except RuleNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return FeedbackResponse(
        rule_id=result.rule_id,
        previous_status=result.previous_status,
        new_status=result.new_status,
        previous_confidence=result.previous_confidence,
        new_confidence=result.new_confidence,
        success_count=result.success_count,
        failure_count=result.failure_count,
    )


@router.post("/rules/{rule_id}/promote", response_model=ReplayPromoteResponse)
async def promote_candidate_rule_endpoint(
    rule_id: str,
    payload: ReplayPromoteRequest,
    request: Request,
) -> ReplayPromoteResponse:
    if (payload.retention_score is None) != (payload.ood_pass_rate_delta is None):
        raise HTTPException(
            status_code=422,
            detail="retention_score and ood_pass_rate_delta must both be provided or both omitted.",
        )

    state_graph: SymbolicStateGraph = request.app.state.state_graph
    try:
        result = state_graph.replay_and_promote_candidate(
            rule_id,
            env_id=payload.env_id,
            min_support=payload.min_support,
            min_pass_rate=payload.min_pass_rate,
            promoted_confidence=payload.promoted_confidence,
            run_id=payload.run_id,
            anchor_regime_signature=payload.anchor_regime_signature,
            regime_chain=payload.regime_chain,
            retention_score=payload.retention_score,
            ood_pass_rate_delta=payload.ood_pass_rate_delta,
            min_retention_score=payload.min_retention_score,
            min_ood_delta=payload.min_ood_delta,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    return ReplayPromoteResponse(
        rule_id=result.rule_id,
        promoted=result.promoted,
        previous_status=result.previous_status,
        new_status=result.new_status,
        matched_transitions=result.matched_transitions,
        failed_transitions=result.failed_transitions,
        pass_rate=result.pass_rate,
        reason=result.reason,
        evidence_ids=result.evidence_ids,
        consolidation_id=result.consolidation_id,
    )


@router.post("/rules/{rule_id}/quarantine", response_model=RuleActionResponse)
async def quarantine_rule_endpoint(
    rule_id: str,
    payload: QuarantineRuleRequest,
    request: Request,
) -> RuleActionResponse:
    revisor: RuleRevisor = request.app.state.rule_revisor
    try:
        result = revisor.quarantine_on_contradiction(
            rule_id,
            reason=payload.reason,
            run_id=payload.run_id,
            evidence_ids=payload.evidence_ids,
        )
    except RuleNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return RuleActionResponse(
        rule_id=result.rule_id,
        status=result.new_status,
        regime_signature=result.regime_signature,
        confidence=result.new_confidence,
    )


@router.post("/rules/{rule_id}/rollback", response_model=RuleActionResponse)
async def rollback_rule_endpoint(rule_id: str, request: Request) -> RuleActionResponse:
    db: DeltaCoreDB = request.app.state.db
    restored = db.rollback_rule(rule_id)
    if not restored:
        raise HTTPException(
            status_code=404,
            detail=f"No rollback snapshot available for rule '{rule_id}'.",
        )
    with db.connection() as conn:
        row = conn.execute("SELECT * FROM rules WHERE rule_id = ?", (rule_id,)).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail=f"Rule '{rule_id}' not found.")
    return RuleActionResponse(
        rule_id=rule_id,
        status=str(row["status"]),
        regime_signature=str(row["regime_signature"] or "global"),
        confidence=float(row["confidence"]),
    )


@router.get("/consolidations/{domain}", response_model=list[ConsolidationRunRecord])
async def list_consolidation_runs_endpoint(
    domain: str,
    request: Request,
    limit: int = Query(default=50, ge=1, le=200),
) -> list[ConsolidationRunRecord]:
    db: DeltaCoreDB = request.app.state.db
    rows = db.list_consolidation_runs(domain, limit=limit)
    return [ConsolidationRunRecord(**row) for row in rows]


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