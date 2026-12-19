"""FastAPI entrypoint, middleware (rate limit, CORS), and router mounts."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.advisory import router as advisory_router
from app.api.ewm import router as ewm_router
from app.config import ProviderConfigError, Settings, get_settings
from app.core.approval_gate import (
    ActionNotFoundError,
    ApprovalGate,
    ApprovalReplayError,
    InvalidApprovalTokenError,
    WriteBlockedError,
)
from app.core.guardrails import (
    BudgetExceededError,
    GuardrailEngine,
    LoopDetectedError,
    SessionExpiredError,
)
from app.core.llm_router import LLMRouter, ProviderCallError, ProviderRateLimitError
from app.memory.db import DeltaCoreDB
from app.memory.rule_revision import RuleNotFoundError, RuleRevisor
from app.memory.state_graph import SymbolicStateGraph
from app.schemas import HealthResponse
from app.world_model.loop import PredictionErrorController


def create_app(
    settings: Settings | None = None,
    guardrails: GuardrailEngine | None = None,
    llm_router: LLMRouter | None = None,
    *,
    db: DeltaCoreDB | None = None,
    approval_gate: ApprovalGate | None = None,
    ewm_controller: PredictionErrorController | None = None,
    models_dir: str | Path = "workspace/models",
    ewm_env_id: str = "default",
) -> FastAPI:
    """Build a configured FastAPI application instance."""
    cfg = settings or get_settings()
    engine = guardrails or GuardrailEngine(
        max_run_cost_usd=cfg.max_run_cost_usd,
        daily_cost_cap_usd=cfg.daily_cost_cap_usd,
        session_idle_timeout_sec=cfg.session_idle_timeout_sec,
        rate_limit_per_minute=cfg.rate_limit_per_minute,
    )
    router = llm_router or LLMRouter(settings=cfg)
    database = db or DeltaCoreDB(cfg.database_url)
    state_graph = SymbolicStateGraph(database)
    revisor = RuleRevisor(database)
    gate = approval_gate or ApprovalGate(database)

    app = FastAPI(title="DeltaCore Agent API", version="0.1.0")
    app.state.settings = cfg
    app.state.guardrails = engine
    app.state.llm_router = router
    app.state.db = database
    app.state.state_graph = state_graph
    app.state.rule_revisor = revisor
    app.state.approval_gate = gate
    app.state.ewm_controller = ewm_controller
    app.state.models_dir = Path(models_dir)
    app.state.ewm_env_id = ewm_env_id

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:3000",
            "http://127.0.0.1:3000",
            "http://localhost:8000",
            "http://127.0.0.1:8000",
        ],
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization"],
    )

    @app.middleware("http")
    async def rate_limit_middleware(request: Request, call_next):
        if request.url.path.startswith("/v1/"):
            client_id = request.client.host if request.client else "unknown"
            allowed, retry_after = request.app.state.guardrails.check_rate_limit(client_id)
            if not allowed:
                return JSONResponse(
                    status_code=429,
                    content={
                        "error": "Rate limit exceeded. Retry later.",
                        "code": "rate_limit_exceeded",
                        "diagnostics": {"retry_after_sec": retry_after},
                    },
                    headers={"Retry-After": str(retry_after)},
                )
        return await call_next(request)

    @app.exception_handler(BudgetExceededError)
    async def handle_budget_exceeded(_: Request, exc: BudgetExceededError) -> JSONResponse:
        return JSONResponse(
            status_code=402,
            content={
                "error": exc.message,
                "code": exc.code,
                "status": "aborted",
                "diagnostics": exc.diagnostics,
            },
        )

    @app.exception_handler(LoopDetectedError)
    async def handle_loop_detected(_: Request, exc: LoopDetectedError) -> JSONResponse:
        return JSONResponse(
            status_code=409,
            content={
                "error": exc.message,
                "code": exc.code,
                "status": "aborted",
                "diagnostics": exc.diagnostics,
            },
        )

    @app.exception_handler(SessionExpiredError)
    async def handle_session_expired(_: Request, exc: SessionExpiredError) -> JSONResponse:
        return JSONResponse(
            status_code=401,
            content={
                "error": exc.message,
                "code": exc.code,
                "diagnostics": exc.diagnostics,
            },
        )

    @app.exception_handler(WriteBlockedError)
    async def handle_write_blocked(_: Request, exc: WriteBlockedError) -> JSONResponse:
        return JSONResponse(
            status_code=403,
            content={
                "error": exc.message,
                "code": exc.code,
                "diagnostics": exc.diagnostics,
            },
        )

    @app.exception_handler(ActionNotFoundError)
    async def handle_action_not_found(_: Request, exc: ActionNotFoundError) -> JSONResponse:
        return JSONResponse(
            status_code=404,
            content={
                "error": exc.message,
                "code": exc.code,
                "diagnostics": exc.diagnostics,
            },
        )

    @app.exception_handler(RuleNotFoundError)
    async def handle_rule_not_found(_: Request, exc: RuleNotFoundError) -> JSONResponse:
        return JSONResponse(
            status_code=404,
            content={
                "error": str(exc),
                "code": "rule_not_found",
                "diagnostics": {},
            },
        )

    @app.exception_handler(InvalidApprovalTokenError)
    async def handle_invalid_approval_token(
        _: Request,
        exc: InvalidApprovalTokenError,
    ) -> JSONResponse:
        return JSONResponse(
            status_code=401,
            content={
                "error": exc.message,
                "code": exc.code,
                "diagnostics": exc.diagnostics,
            },
        )

    @app.exception_handler(ApprovalReplayError)
    async def handle_approval_replay(_: Request, exc: ApprovalReplayError) -> JSONResponse:
        return JSONResponse(
            status_code=409,
            content={
                "error": exc.message,
                "code": exc.code,
                "diagnostics": exc.diagnostics,
            },
        )

    @app.exception_handler(ProviderConfigError)
    async def handle_provider_error(_: Request, exc: ProviderConfigError) -> JSONResponse:
        return JSONResponse(
            status_code=503,
            content={
                "error": str(exc),
                "code": "provider_not_configured",
                "diagnostics": {},
            },
        )

    @app.exception_handler(ProviderRateLimitError)
    async def handle_upstream_rate_limit(_: Request, exc: ProviderRateLimitError) -> JSONResponse:
        return JSONResponse(
            status_code=429,
            content={
                "error": str(exc),
                "code": "upstream_rate_limited",
                "diagnostics": {},
            },
        )

    @app.exception_handler(ProviderCallError)
    async def handle_provider_call_error(_: Request, exc: ProviderCallError) -> JSONResponse:
        return JSONResponse(
            status_code=502,
            content={
                "error": str(exc),
                "code": "provider_call_failed",
                "diagnostics": {},
            },
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(_: Request, _exc: Exception) -> JSONResponse:
        return JSONResponse(
            status_code=500,
            content={
                "error": "Internal server error.",
                "code": "internal_error",
                "diagnostics": {},
            },
        )

    @app.get("/health", response_model=HealthResponse)
    async def health(request: Request) -> HealthResponse:
        active_cfg: Settings = request.app.state.settings
        return HealthResponse(env=active_cfg.deltacore_env, provider=active_cfg.llm_provider)

    app.include_router(advisory_router)
    app.include_router(ewm_router)
    return app


app = create_app()