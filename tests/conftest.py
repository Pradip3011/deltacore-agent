"""Pytest fixtures: ephemeral SQLite DB, Settings, GuardrailEngine, and TestClient."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from decimal import Decimal
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.core.guardrails import GuardrailEngine
from app.core.llm_router import LLMRouter
from app.main import create_app
from app.memory.db import DeltaCoreDB


class FakeClock:
    """Deterministic monotonic clock for timeout and rate-limit tests."""

    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture
def fake_clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def test_settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        deltacore_env="test",
        llm_provider="mock",
        max_run_cost_usd=Decimal("0.50"),
        daily_cost_cap_usd=Decimal("5.00"),
        max_patch_retries=3,
        session_idle_timeout_sec=300,
        rate_limit_per_minute=60,
        database_url=f"sqlite:///{tmp_path / 'deltacore_test.db'}",
    )


@pytest.fixture
def test_db(test_settings: Settings) -> Iterator[DeltaCoreDB]:
    db = DeltaCoreDB(test_settings.database_url)
    try:
        yield db
    finally:
        db.close()


@pytest.fixture
def guardrail_engine(fake_clock: FakeClock) -> GuardrailEngine:
    return GuardrailEngine(
        max_run_cost_usd=Decimal("0.50"),
        daily_cost_cap_usd=Decimal("5.00"),
        session_idle_timeout_sec=300,
        rate_limit_per_minute=60,
        clock=fake_clock,
        date_provider=lambda: "2026-12-18",
    )


@pytest.fixture
def client(
    test_settings: Settings,
    guardrail_engine: GuardrailEngine,
    test_db: DeltaCoreDB,
    tmp_path: Path,
) -> TestClient:
    app = create_app(
        settings=test_settings,
        guardrails=guardrail_engine,
        db=test_db,
        models_dir=tmp_path / "models",
    )
    return TestClient(app)


@pytest.fixture
def app_factory(tmp_path: Path) -> Callable[..., TestClient]:
    def _build(
        settings: Settings,
        guardrails: GuardrailEngine | None = None,
        llm_router: LLMRouter | None = None,
        db: DeltaCoreDB | None = None,
        raise_server_exceptions: bool = True,
    ) -> TestClient:
        active_db = db
        if active_db is None and settings.database_url == "sqlite:///./workspace/deltacore.db":
            active_db = DeltaCoreDB("sqlite:///:memory:")
        app = create_app(
            settings=settings,
            guardrails=guardrails,
            llm_router=llm_router,
            db=active_db,
            models_dir=tmp_path / "models",
        )
        return TestClient(app, raise_server_exceptions=raise_server_exceptions)

    return _build