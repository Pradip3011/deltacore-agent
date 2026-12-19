"""P0 tests: Scenario_01 & Scenario_Outline_01 (10-to-3, isolation, retries, 422/503/429)."""

from __future__ import annotations

import json
from collections import Counter
from decimal import Decimal

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.config import Settings
from app.core.guardrails import GuardrailEngine
from app.core.llm_router import (
    LLMRequest,
    LLMResponse,
    LLMRouter,
    MockLLMBackend,
    ProviderCallError,
    ProviderRateLimitError,
)
from app.main import create_app
from app.pipeline.extractor import ConstraintExtractor
from app.pipeline.generator import DivergentGenerator
from app.pipeline.judge import RealityCheckJudge

VALID_PAYLOAD = {
    "domain": "Operations",
    "objective": "Reduce monthly cloud infrastructure costs by 30 percent.",
    "budget": 500.0,
    "timeline": "30 days",
    "geography": "India",
    "technical_limits": ["8GB RAM local dev machine", "No production downtime"],
}


def _make_ten_candidates(attempt: int, summary_tag: str) -> list[dict]:
    categories = (
        ["conventional"] * 3
        + ["low_cost"] * 3
        + ["automated"] * 2
        + ["unconventional"] * 2
    )
    return [
        {
            "id": f"a{attempt}-c{idx}",
            "title": f"Option {attempt}-{idx}",
            "category": cat,
            "summary": f"{summary_tag} candidate {idx} on attempt {attempt}",
            "assumptions": ["Local execution"],
            "trade_offs": ["Small pilot needed"],
            "first_experiment": f"Run experiment {idx}",
        }
        for idx, cat in enumerate(categories, start=1)
    ]


def test_health_endpoint_ok(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "env": "test", "provider": "mock"}


@pytest.mark.parametrize(
    "payload",
    [
        {
            "domain": "Operations",
            "objective": "   ",
            "budget": -100.0,
            "timeline": "30 days",
        },
        {
            "objective": "Automate regression QA",
            "budget": 250.0,
        },
        {
            **VALID_PAYLOAD,
            "technical_limits": ["valid limit", "   "],
        },
    ],
    ids=[
        "empty_objective_and_negative_budget",
        "missing_domain_and_timeline",
        "blank_technical_limit",
    ],
)
def test_invalid_advisory_request_returns_422_without_provider_call(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    payload: dict,
) -> None:
    calls: list[str] = []

    def spy_assert_ready(self: Settings) -> None:
        calls.append(self.llm_provider)

    monkeypatch.setattr(Settings, "assert_provider_ready", spy_assert_ready)

    response = client.post("/v1/advisory", json=payload)
    assert response.status_code == 422
    assert calls == []


def test_unset_gemini_api_key_returns_503_without_leaking_secrets(app_factory) -> None:
    bad_settings = Settings(
        _env_file=None,
        deltacore_env="test",
        llm_provider="gemini",
        gemini_api_key=SecretStr(""),
    )
    test_client = app_factory(bad_settings)

    response = test_client.post("/v1/advisory", json=VALID_PAYLOAD)
    assert response.status_code == 503
    raw_text = response.text
    assert response.json()["code"] == "provider_not_configured"
    assert "Traceback" not in raw_text
    assert "GEMINI_API_KEY" not in raw_text


def test_mock_advisory_pipeline_returns_top_3_with_isolated_judge(
    test_settings: Settings,
    guardrail_engine: GuardrailEngine,
    app_factory,
) -> None:
    backend = MockLLMBackend()
    router = LLMRouter(settings=test_settings, backend=backend)
    test_client = app_factory(test_settings, guardrails=guardrail_engine, llm_router=router)

    response = test_client.post("/v1/advisory", json=VALID_PAYLOAD)
    assert response.status_code == 200
    body = response.json()

    assert body["status"] == "completed"
    assert body["fallback_used"] is False
    assert body["retries_used"] == 0
    assert body["total_cost_usd"] == 0.0
    assert len(body["top_solutions"]) == 3
    assert body["diagnostics"]["evaluated_candidates"] == 10
    assert body["diagnostics"]["judge_isolated"] is True

    # Verify all returned solutions meet >= 8.0 and are sorted descending
    overalls = [s["score"]["overall"] for s in body["top_solutions"]]
    assert all(score >= 8.0 for score in overalls)
    assert overalls == sorted(overalls, reverse=True)

    # Verify exact 3+3+2+2 category distribution and ZERO Generator CoT leakage into Judge
    gen_call, judge_call = backend.calls[0], backend.calls[1]
    assert gen_call.role == "generator"
    assert judge_call.role == "judge"
    assert "INTERNAL_GENERATOR_COT" not in judge_call.user_prompt
    assert "generator_cot" not in judge_call.user_prompt

    judge_payload = json.loads(judge_call.user_prompt)
    counts = Counter(c["category"] for c in judge_payload["candidates"])
    assert counts == {
        "conventional": 3,
        "low_cost": 3,
        "automated": 2,
        "unconventional": 2,
    }


def test_orchestrator_exhausts_retries_and_returns_partial_fallback(
    test_settings: Settings,
    guardrail_engine: GuardrailEngine,
    app_factory,
) -> None:
    def low_score_handler(req: LLMRequest) -> LLMResponse:
        attempt = int(req.metadata["attempt"])
        if req.role == "generator":
            payload = {
                "generator_cot": f"SECRET_COT_ATTEMPT_{attempt}",
                "candidates": _make_ten_candidates(attempt, f"batch-{attempt}"),
            }
            return LLMResponse(
                text=json.dumps(payload),
                provider="mock",
                model="mock-custom-scripted",
                cost_usd=Decimal("0.05"),
            )
        assert f"SECRET_COT_ATTEMPT_{attempt}" not in req.user_prompt
        candidates = json.loads(req.user_prompt)["candidates"]
        scores = {
            c["id"]: {
                "feasibility": 6.0,
                "cost_effort": 6.0,
                "time_to_impact": 6.0,
                "real_world_risk": 6.0,
            }
            for c in candidates
        }
        return LLMResponse(
            text=json.dumps({"scores": scores}),
            provider="mock",
            model="mock-custom-scripted",
            cost_usd=Decimal("0.03"),
        )

    router = LLMRouter(settings=test_settings, backend=MockLLMBackend(low_score_handler))
    test_client = app_factory(test_settings, guardrails=guardrail_engine, llm_router=router)

    response = test_client.post("/v1/advisory", json=VALID_PAYLOAD)
    assert response.status_code == 200
    body = response.json()

    assert body["status"] == "partial_fallback"
    assert body["fallback_used"] is True
    assert body["retries_used"] == 2  # 3 total attempts = 2 retries
    assert body["diagnostics"]["attempts_run"] == 3
    assert len(body["top_solutions"]) == 3
    # 3 attempts * (0.05 + 0.03) = 0.24
    assert body["total_cost_usd"] == pytest.approx(0.24)


def test_orchestrator_halts_identical_retry_batch_with_409(
    test_settings: Settings,
    guardrail_engine: GuardrailEngine,
    app_factory,
) -> None:
    def stuck_handler(req: LLMRequest) -> LLMResponse:
        if req.role == "generator":
            payload = {
                "generator_cot": "stuck",
                "candidates": _make_ten_candidates(1, "stuck"),
            }
            return LLMResponse(
                text=json.dumps(payload),
                provider="mock",
                model="mock-custom-scripted",
                cost_usd=Decimal("0.02"),
            )
        candidates = json.loads(req.user_prompt)["candidates"]
        scores = {
            c["id"]: {
                "feasibility": 5.0,
                "cost_effort": 5.0,
                "time_to_impact": 5.0,
                "real_world_risk": 5.0,
            }
            for c in candidates
        }
        return LLMResponse(
            text=json.dumps({"scores": scores}),
            provider="mock",
            model="mock-custom-scripted",
            cost_usd=Decimal("0.02"),
        )

    router = LLMRouter(settings=test_settings, backend=MockLLMBackend(stuck_handler))
    test_client = app_factory(test_settings, guardrails=guardrail_engine, llm_router=router)

    response = test_client.post("/v1/advisory", json=VALID_PAYLOAD)
    assert response.status_code == 409
    assert response.json()["code"] == "loop_detected"


def test_orchestrator_aborts_with_402_when_spend_cap_exceeded(
    test_settings: Settings,
    guardrail_engine: GuardrailEngine,
    app_factory,
) -> None:
    def expensive_handler(req: LLMRequest) -> LLMResponse:
        return LLMResponse(
            text="{}",
            provider="mock",
            model="mock-deterministic-v1",
            cost_usd=Decimal("0.30"),
        )

    router = LLMRouter(settings=test_settings, backend=MockLLMBackend(expensive_handler))
    test_client = app_factory(test_settings, guardrails=guardrail_engine, llm_router=router)

    # Generator costs 0.30 (ok), Judge attempts another 0.30 -> 0.60 > 0.50 cap -> HTTP 402
    response = test_client.post("/v1/advisory", json=VALID_PAYLOAD)
    assert response.status_code == 402
    assert response.json()["code"] == "run_budget_exceeded"


@pytest.mark.asyncio
async def test_llm_router_backs_off_on_429_and_succeeds(test_settings: Settings) -> None:
    attempts = {"count": 0}

    def flaky_handler(req: LLMRequest) -> LLMResponse:
        attempts["count"] += 1
        if attempts["count"] <= 2:
            raise ProviderRateLimitError("HTTP 429")
        return LLMResponse(text='{"ok": true}', provider="mock", model="mock-flaky")

    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    router = LLMRouter(
        settings=test_settings,
        backend=MockLLMBackend(flaky_handler),
        max_429_retries=3,
        base_backoff_sec=0.5,
        sleep_fn=fake_sleep,
    )
    resp = await router.complete(LLMRequest(role="generator", system_prompt="s", user_prompt="u"))
    assert resp.attempts == 3
    assert sleeps == [0.5, 1.0]
    assert router.recorded_backoffs == [0.5, 1.0]


@pytest.mark.asyncio
async def test_llm_router_backs_off_on_503_and_succeeds(test_settings: Settings) -> None:
    attempts = {"count": 0}

    def flaky_503_handler(req: LLMRequest) -> LLMResponse:
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise ProviderCallError("HTTP 503 Service Unavailable")
        return LLMResponse(text='{"ok": true}', provider="mock", model="mock-flaky-503")

    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    router = LLMRouter(
        settings=test_settings,
        backend=MockLLMBackend(flaky_503_handler),
        max_429_retries=2,
        base_backoff_sec=0.25,
        sleep_fn=fake_sleep,
    )
    resp = await router.complete(LLMRequest(role="generator", system_prompt="s", user_prompt="u"))
    assert resp.attempts == 2
    assert sleeps == [0.25]
    assert router.recorded_backoffs == [0.25]


@pytest.mark.asyncio
async def test_generator_accepts_fenced_json_and_rejects_truncated_json(
    test_settings: Settings,
    guardrail_engine: GuardrailEngine,
) -> None:
    constraints = ConstraintExtractor().extract(
        type("Req", (), VALID_PAYLOAD)()  # type: ignore[arg-type]
    ) if False else None

    from app.schemas import AdvisoryRequest

    constraints = ConstraintExtractor().extract(AdvisoryRequest(**VALID_PAYLOAD))

    def fenced_handler(req: LLMRequest) -> LLMResponse:
        payload = {
            "generator_cot": "fenced ok",
            "candidates": _make_ten_candidates(1, "fenced"),
        }
        return LLMResponse(
            text=f"```json\n{json.dumps(payload)}\n```",
            provider="mock",
            model="mock-custom-scripted",
            cost_usd=Decimal("0.01"),
        )

    router = LLMRouter(settings=test_settings, backend=MockLLMBackend(fenced_handler))
    generator = DivergentGenerator(router)
    batch = await generator.generate(constraints, run_id="run-fenced", guardrails=guardrail_engine)
    assert len(batch.candidates) == 10

    def truncated_handler(req: LLMRequest) -> LLMResponse:
        return LLMResponse(
            text='{"generator_cot":"oops","candidates":[{"id":"c1"',
            provider="mock",
            model="mock-custom-scripted",
            cost_usd=Decimal("0.01"),
        )

    bad_router = LLMRouter(settings=test_settings, backend=MockLLMBackend(truncated_handler))
    bad_generator = DivergentGenerator(bad_router)
    with pytest.raises(ProviderCallError):
        await bad_generator.generate(constraints, run_id="run-trunc", guardrails=guardrail_engine)


@pytest.mark.asyncio
async def test_judge_clamps_0_to_100_and_out_of_range_scores(
    test_settings: Settings,
    guardrail_engine: GuardrailEngine,
) -> None:
    from app.schemas import AdvisoryRequest, SolutionCandidate

    constraints = ConstraintExtractor().extract(AdvisoryRequest(**VALID_PAYLOAD))
    candidates = [
        SolutionCandidate.model_validate(item)
        for item in _make_ten_candidates(1, "clamp")
    ]

    def clamped_scores_handler(req: LLMRequest) -> LLMResponse:
        payload = json.loads(req.user_prompt)
        scores = {}
        for idx, cand in enumerate(payload["candidates"]):
            if idx == 0:
                scores[cand["id"]] = {
                    "feasibility": 95,
                    "cost_effort": 85,
                    "time_to_impact": 90,
                    "real_world_risk": 80,
                }
            else:
                scores[cand["id"]] = {
                    "feasibility": -3.0,
                    "cost_effort": 150.0,
                    "time_to_impact": 7.0,
                    "real_world_risk": 8.0,
                }
        return LLMResponse(
            text=f"```json\n{json.dumps({'scores': scores})}\n```",
            provider="mock",
            model="mock-custom-scripted",
            cost_usd=Decimal("0.01"),
        )

    router = LLMRouter(settings=test_settings, backend=MockLLMBackend(clamped_scores_handler))
    judge = RealityCheckJudge(router, min_score_threshold=8.0)
    result = await judge.evaluate(constraints, candidates, run_id="run-clamp", guardrails=guardrail_engine)

    top = result.scored_candidates[0].score
    assert top is not None
    assert top.feasibility == 9.5
    assert top.cost_effort == 8.5
    assert top.time_to_impact == 9.0
    assert top.real_world_risk == 8.0

    clamped_low = next(c for c in result.scored_candidates if c.id != result.scored_candidates[0].id)
    assert clamped_low.score is not None
    assert clamped_low.score.feasibility == 0.0
    assert clamped_low.score.cost_effort == 10.0


def test_unexpected_exception_returns_500_without_traceback(test_settings: Settings) -> None:
    app = create_app(settings=test_settings)

    @app.get("/v1/boom")
    async def boom() -> None:
        raise RuntimeError("super-secret-internal-token-123")

    safe_client = TestClient(app, raise_server_exceptions=False)
    response = safe_client.get("/v1/boom")
    assert response.status_code == 500
    assert response.json()["code"] == "internal_error"
    assert "super-secret-internal-token-123" not in response.text
    assert "Traceback" not in response.text