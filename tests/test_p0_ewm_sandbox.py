"""P0 tests: Scenario_05 & EWM prediction-error loop + sandbox escape blocks."""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path

import pytest

from app.config import Settings
from app.core.guardrails import BudgetExceededError, GuardrailEngine, LoopDetectedError
from app.core.llm_router import LLMRequest, LLMResponse, LLMRouter, MockLLMBackend
from app.envs.mock_grid_env import MockGridEnv
from app.world_model.loop import ModelPatchFailedError, PredictionErrorController
from app.world_model.patcher import ModelPatcher, effective_code_length
from app.world_model.sandbox import _minimal_subprocess_env
from app.world_model.verifier import verify_model_code, verify_model_file

VALID_WALL_AND_BOUND_MODEL = """# Verified model (bounds + walls).

def predict_next_state(state, action):
    deltas = {"UP": (0, -1), "DOWN": (0, 1), "LEFT": (-1, 0), "RIGHT": (1, 0)}
    dx, dy = deltas.get(action, (0, 0))
    nx = max(0, min(state["width"] - 1, state["x"] + dx))
    ny = max(0, min(state["height"] - 1, state["y"] + dy))
    if [nx, ny] in state["walls"]:
        nx, ny = state["x"], state["y"]
    return {
        "x": nx,
        "y": ny,
        "width": state["width"],
        "height": state["height"],
        "walls": [list(w) for w in state["walls"]],
        "goal": list(state["goal"]),
        "steps": state["steps"] + 1,
    }


def is_goal_reached(state):
    return [state["x"], state["y"]] == state["goal"]
"""


@pytest.mark.asyncio
async def test_ewm_self_patches_wall_and_bounds_then_navigates_zero_llm_calls(
    tmp_path: Path,
    test_settings: Settings,
    guardrail_engine: GuardrailEngine,
) -> None:
    env = MockGridEnv()
    backend = MockLLMBackend()
    router = LLMRouter(settings=test_settings, backend=backend)
    controller = PredictionErrorController(
        env=env,
        patcher=ModelPatcher(router),
        guardrails=guardrail_engine,
        models_dir=tmp_path / "models",
        mdl_refactor_interval=0,
    )

    # Step 1: (0,0) -> RIGHT -> (1,0) matches naive v1 with zero LLM calls.
    step1 = await controller.step_and_learn("RIGHT")
    assert step1.prediction_matched is True
    assert step1.patched is False
    assert step1.model_version == 1
    assert len(backend.calls) == 0

    # Step 2: (1,0) -> RIGHT hits wall (2,0), stays (1,0) -> patches v2 (walls).
    step2 = await controller.step_and_learn("RIGHT")
    assert step2.prediction_matched is False
    assert step2.patched is True
    assert step2.model_version == 2
    assert len(backend.calls) == 1

    # Step 3: (1,0) -> UP hits outer boundary, stays (1,0) -> patches v3 (bounds + walls).
    step3 = await controller.step_and_learn("UP")
    assert step3.prediction_matched is False
    assert step3.patched is True
    assert step3.model_version == 3
    assert len(backend.calls) == 2

    # Navigate around the wall to goal (4,4): every step matches with 0 extra LLM calls.
    final = step3
    for action in ["DOWN", "DOWN", "DOWN", "RIGHT", "RIGHT", "RIGHT", "DOWN"]:
        final = await controller.step_and_learn(action)
        assert final.prediction_matched is True
        assert final.patched is False

    assert final.goal_reached is True
    assert len(backend.calls) == 2
    replay = verify_model_file(controller.model_path, controller.store.get_all_transitions())
    assert replay.passed is True
    assert replay.passed_count == 10


@pytest.mark.parametrize(
    "bad_code",
    [
        "import os\ndef predict_next_state(s, a): return s\ndef is_goal_reached(s): return False",
        ("from pathlib import Path\n"
        "def predict_next_state(s, a): return s\n"
        "def is_goal_reached(s): return False"),
        ("def predict_next_state(s, a): return open('x').read()\n"
        "def is_goal_reached(s): return False"),
        ("def predict_next_state(s, a): return ().__class__.__mro__\n"
        "def is_goal_reached(s): return False"),
        "def predict_next_state(s, a): return eval('1+1')\ndef is_goal_reached(s): return False",
        "def predict_next_state(s, a): return s",
    ],
    ids=[
        "import_os",
        "from_pathlib",
        "open_call",
        "dunder_escape",
        "eval_call",
        "missing_goal_fn",
    ],
)
def test_sandbox_blocks_unsafe_or_invalid_world_models(bad_code: str) -> None:
    env = MockGridEnv()
    sample = [{"state": env.get_state(), "action": "UP", "next_state": env.get_state()}]
    result = verify_model_code(bad_code, sample)
    assert result.passed is False
    assert result.first_failure_diff


def test_sandbox_kills_infinite_loop_and_reports_runtime_error() -> None:
    env = MockGridEnv()
    sample = [{"state": env.get_state(), "action": "UP", "next_state": env.get_state()}]

    loop_code = (
        "def predict_next_state(s, a):\n"
        "    while True:\n"
        "        pass\n"
        "def is_goal_reached(s): return False\n"
    )
    timeout_res = verify_model_code(loop_code, sample, timeout_sec=0.5)
    assert timeout_res.passed is False
    assert timeout_res.timed_out is True

    crash_code = (
        "def predict_next_state(s, a): return 1 / 0\n"
        "def is_goal_reached(s): return False\n"
    )
    crash_res = verify_model_code(crash_code, sample)
    assert crash_res.passed is False
    assert "ZeroDivisionError" in crash_res.first_failure_diff


def test_sandbox_env_excludes_parent_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "dummy-secret-for-test")
    env_map = _minimal_subprocess_env()
    assert "GEMINI_API_KEY" not in env_map


@pytest.mark.asyncio
async def test_verifier_rejects_regression_and_retries_with_diff_feedback(
    tmp_path: Path,
    test_settings: Settings,
    guardrail_engine: GuardrailEngine,
) -> None:
    calls = {"count": 0}

    def scripted_handler(req: LLMRequest) -> LLMResponse:
        calls["count"] += 1
        if calls["count"] == 1:
            regressed = (
                "def predict_next_state(s, a): return s\n"
                "def is_goal_reached(s): return False\n"
            )
            return LLMResponse(
                text=json.dumps({"code": regressed}),
                provider="mock",
                model="mock-scripted",
                cost_usd=Decimal("0.02"),
            )
        assert "Transition 0 failed" in req.user_prompt
        return LLMResponse(
            text=json.dumps({"code": VALID_WALL_AND_BOUND_MODEL}),
            provider="mock",
            model="mock-scripted",
            cost_usd=Decimal("0.02"),
        )

    router = LLMRouter(settings=test_settings, backend=MockLLMBackend(scripted_handler))
    controller = PredictionErrorController(
        env=MockGridEnv(),
        patcher=ModelPatcher(router),
        guardrails=guardrail_engine,
        models_dir=tmp_path / "models",
        mdl_refactor_interval=0,
    )

    await controller.step_and_learn("RIGHT")
    outcome = await controller.step_and_learn("RIGHT")
    assert outcome.patched is True
    assert outcome.patch_attempts == 2
    assert controller.model_version == 2


@pytest.mark.asyncio
async def test_mdl_refactor_commits_only_shorter_verified_model(
    tmp_path: Path,
    test_settings: Settings,
    guardrail_engine: GuardrailEngine,
) -> None:
    controller = PredictionErrorController(
        env=MockGridEnv(),
        patcher=ModelPatcher(LLMRouter(settings=test_settings, backend=MockLLMBackend())),
        guardrails=guardrail_engine,
        models_dir=tmp_path / "models",
        mdl_refactor_interval=2,
    )

    v1_len = effective_code_length(controller.model_code)
    await controller.step_and_learn("RIGHT")
    outcome = await controller.step_and_learn("RIGHT")

    assert outcome.patched is True
    assert outcome.mdl_refactored is True
    assert outcome.model_version == 3
    assert effective_code_length(controller.model_code) < v1_len


@pytest.mark.asyncio
async def test_patch_loop_aborts_on_duplicate_candidate_or_budget_cap(
    tmp_path: Path,
    test_settings: Settings,
    guardrail_engine: GuardrailEngine,
) -> None:
    def stuck_handler(_req: LLMRequest) -> LLMResponse:
        bad = "def predict_next_state(s, a): return s\ndef is_goal_reached(s): return False\n"
        return LLMResponse(
            text=json.dumps({"code": bad}),
            provider="mock",
            model="mock-scripted",
        )

    stuck_router = LLMRouter(
        settings=test_settings,
        backend=MockLLMBackend(stuck_handler),
    )
    stuck_ctrl = PredictionErrorController(
        env=MockGridEnv(),
        patcher=ModelPatcher(stuck_router),
        guardrails=guardrail_engine,
        models_dir=tmp_path / "stuck",
        mdl_refactor_interval=0,
    )
    await stuck_ctrl.step_and_learn("RIGHT")
    with pytest.raises(LoopDetectedError):
        await stuck_ctrl.step_and_learn("RIGHT")

    def pricey_handler(_req: LLMRequest) -> LLMResponse:
        return LLMResponse(
            text="{}",
            provider="mock",
            model="mock-deterministic-v1",
            cost_usd=Decimal("0.60"),
        )

    pricey_router = LLMRouter(
        settings=test_settings,
        backend=MockLLMBackend(pricey_handler),
    )
    pricey_ctrl = PredictionErrorController(
        env=MockGridEnv(),
        patcher=ModelPatcher(pricey_router),
        guardrails=GuardrailEngine(max_run_cost_usd=Decimal("0.50")),
        models_dir=tmp_path / "pricey",
        mdl_refactor_interval=0,
    )
    await pricey_ctrl.step_and_learn("RIGHT")
    with pytest.raises(BudgetExceededError):
        await pricey_ctrl.step_and_learn("RIGHT")


@pytest.mark.asyncio
async def test_patch_exhausts_retries_and_raises_model_patch_failed(
    tmp_path: Path,
    test_settings: Settings,
    guardrail_engine: GuardrailEngine,
) -> None:
    attempts = {"n": 0}

    def distinct_wrong_handler(_req: LLMRequest) -> LLMResponse:
        attempts["n"] += 1
        step_inc = attempts["n"] + 5
        bad = (
            f"# attempt {attempts['n']}\n"
            f"def predict_next_state(s, a): return {{**s, 'steps': s['steps'] + {step_inc}}}\n"
            "def is_goal_reached(s): return False\n"
        )
        return LLMResponse(
            text=json.dumps({"code": bad}),
            provider="mock",
            model="mock-scripted",
        )

    ctrl = PredictionErrorController(
        env=MockGridEnv(),
        patcher=ModelPatcher(
            LLMRouter(settings=test_settings, backend=MockLLMBackend(distinct_wrong_handler))
        ),
        guardrails=guardrail_engine,
        models_dir=tmp_path / "exhaust",
        max_patch_retries=3,
        mdl_refactor_interval=0,
    )
    await ctrl.step_and_learn("RIGHT")
    with pytest.raises(ModelPatchFailedError):
        await ctrl.step_and_learn("RIGHT")
    assert attempts["n"] == 3