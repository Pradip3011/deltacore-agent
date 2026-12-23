"""HTTP routes for the persistent EWM controller (V3.7.1).

Run with one server worker per environment. The asyncio lock serializes HTTP
operations within that worker; it is not a distributed execution lock.
Legacy adoption is an explicit offline maintenance operation, never an HTTP action.
"""
from __future__ import annotations

import asyncio

from fastapi import APIRouter, FastAPI, HTTPException, Request

from app.config import Settings
from app.core.guardrails import GuardrailEngine
from app.core.llm_router import LLMRouter
from app.envs.mock_grid_env import MockGridEnv
from app.memory.db import DeltaCoreDB, SQLiteTransitionStore
from app.schemas import EWMStateResponse, EWMStepRequest, EWMStepResponse
from app.world_model.loop import PredictionErrorController
from app.world_model.model_registry import ModelRegistry, ModelRegistryError
from app.world_model.patcher import ModelPatcher

router = APIRouter(prefix="/v1/ewm", tags=["ewm"])
EWM_MODEL_CONTRACT = "mock-grid-v1"


def _ewm_lock(app: FastAPI) -> asyncio.Lock:
    # Called only from the owning server event loop, before any await.
    lock = getattr(app.state, "ewm_operation_lock", None)
    if lock is None:
        lock = asyncio.Lock()
        app.state.ewm_operation_lock = lock
    return lock


def get_ewm_controller(app: FastAPI) -> PredictionErrorController:
    """Lazy verified recovery; callers must hold the EWM operation lock."""
    existing: PredictionErrorController | None = app.state.ewm_controller
    if existing is not None:
        return existing

    cfg: Settings = app.state.settings
    db: DeltaCoreDB = app.state.db
    guardrails: GuardrailEngine = app.state.guardrails
    llm_router: LLMRouter = app.state.llm_router
    env_id = app.state.ewm_env_id
    store = SQLiteTransitionStore(db, env_id=env_id)
    registry = ModelRegistry(db, env_id=env_id, contract=EWM_MODEL_CONTRACT)
    controller = PredictionErrorController(
        env=MockGridEnv(),
        patcher=ModelPatcher(llm_router),
        guardrails=guardrails,
        models_dir=app.state.models_dir,
        transition_store=store,
        max_patch_retries=cfg.max_patch_retries,
        model_registry=registry,
    )
    app.state.ewm_controller = controller
    return controller


def _recovery_unavailable(exc: ModelRegistryError) -> HTTPException:
    return HTTPException(status_code=503, detail="EWM model recovery or persistence validation failed; operator reconciliation required.")


@router.post("/step", response_model=EWMStepResponse)
async def step_ewm(payload: EWMStepRequest, request: Request) -> EWMStepResponse:
    async with _ewm_lock(request.app):
        active_cfg: Settings = request.app.state.settings
        active_cfg.assert_provider_ready()
        try:
            controller = get_ewm_controller(request.app)
            outcome = await controller.step_and_learn(payload.action)
        except ModelRegistryError as exc:
            raise _recovery_unavailable(exc) from exc
        db: DeltaCoreDB = request.app.state.db
        db.log_audit(
            "ewm_step_completed",
            {
                "action": outcome.action,
                "prediction_matched": outcome.prediction_matched,
                "patched": outcome.patched,
                "model_version": outcome.model_version,
                "transition_count": outcome.transition_count,
            },
            run_id=controller.run_id,
        )
        return EWMStepResponse(
            action=outcome.action,
            predicted_state=outcome.predicted_state,
            actual_state=outcome.actual_state,
            prediction_matched=outcome.prediction_matched,
            patched=outcome.patched,
            patch_attempts=outcome.patch_attempts,
            mdl_refactored=outcome.mdl_refactored,
            model_version=outcome.model_version,
            model_path=outcome.model_path,
            transition_count=outcome.transition_count,
            goal_reached=outcome.goal_reached,
            diagnostics=outcome.diagnostics,
        )


@router.get("/state", response_model=EWMStateResponse)
async def get_ewm_state(request: Request) -> EWMStateResponse:
    async with _ewm_lock(request.app):
        try:
            controller = get_ewm_controller(request.app)
            controller._assert_persistence_ready()
            transitions = controller.store.get_all_transitions()
        except ModelRegistryError as exc:
            raise _recovery_unavailable(exc) from exc
        return EWMStateResponse(
            env_id=request.app.state.ewm_env_id,
            model_version=controller.model_version,
            model_path=str(controller.model_path),
            current_state=controller.env.get_state(),
            transition_count=len(transitions),
            goal_reached=controller.env.is_goal_reached(),
        )
