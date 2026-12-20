"""Main Execute -> Compare -> Patch -> Verify orchestration loop."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from app.core.guardrails import GuardrailEngine, compute_state_hash
from app.envs.base_env import BaseEnvironment
from app.world_model.contract import NAIVE_WORLD_MODEL_CODE
from app.world_model.patcher import ModelPatcher, effective_code_length
from app.world_model.verifier import predict_with_model, verify_model_code


class TransitionStore(Protocol):
    """Storage interface for ground-truth transitions (SQLite plugs in at Step 4)."""

    def log_transition(
        self,
        state: dict[str, Any],
        action: str,
        next_state: dict[str, Any],
    ) -> None: ...

    def get_all_transitions(self) -> list[dict[str, Any]]: ...


class InMemoryTransitionStore:
    """Lightweight in-memory store used until SQLite persistence is wired in Step 4."""

    def __init__(self) -> None:
        self._rows: list[dict[str, Any]] = []

    def log_transition(
        self,
        state: dict[str, Any],
        action: str,
        next_state: dict[str, Any],
    ) -> None:
        self._rows.append(
            {
                "state": copy.deepcopy(state),
                "action": action,
                "next_state": copy.deepcopy(next_state),
            }
        )

    def get_all_transitions(self) -> list[dict[str, Any]]:
        return copy.deepcopy(self._rows)


class ModelPatchFailedError(RuntimeError):
    """Raised when the patcher cannot produce a verified world model within max retries."""


@dataclass(frozen=True)
class StepOutcome:
    """Result of executing one environment step through the prediction-error loop."""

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
    diagnostics: dict[str, Any] = field(default_factory=dict)


class PredictionErrorController:
    """Executes actions, detects prediction errors, and commits only verified model patches."""

    def __init__(
        self,
        *,
        env: BaseEnvironment,
        patcher: ModelPatcher,
        guardrails: GuardrailEngine,
        models_dir: str | Path,
        transition_store: TransitionStore | None = None,
        initial_model_code: str = NAIVE_WORLD_MODEL_CODE,
        run_id: str = "ewm-default",
        max_patch_retries: int = 3,
        mdl_refactor_interval: int = 10,
        sandbox_timeout_sec: float = 3.0,
    ) -> None:
        if max_patch_retries < 1:
            raise ValueError("max_patch_retries must be at least 1.")
        if sandbox_timeout_sec <= 0:
            raise ValueError("sandbox_timeout_sec must be positive.")

        self.env = env
        self.patcher = patcher
        self.guardrails = guardrails
        self.models_dir = Path(models_dir).resolve()
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.store = transition_store or InMemoryTransitionStore()
        self.run_id = run_id.strip() or "ewm-default"
        self.max_patch_retries = int(max_patch_retries)
        self.mdl_refactor_interval = int(mdl_refactor_interval)
        self.sandbox_timeout_sec = float(sandbox_timeout_sec)

        self.model_version = 1
        self.model_code = initial_model_code
        self.model_path = self._write_version(self.model_version, self.model_code)

    def _write_version(self, version: int, code: str) -> Path:
        safe_version = max(1, int(version))
        candidate_path = (self.models_dir / f"world_model_v{safe_version}.py").resolve()
        if candidate_path.parent != self.models_dir:
            raise ValueError("Resolved model path escaped models_dir.")
        candidate_path.write_text(code, encoding="utf-8")
        return candidate_path

    def _commit_model(self, code: str) -> Path:
        self.model_version += 1
        self.model_code = code
        self.model_path = self._write_version(self.model_version, code)
        return self.model_path

    async def _try_mdl_refactor(self, transitions: list[dict[str, Any]]) -> bool:
        candidate = await self.patcher.propose_mdl_refactor(
            self.model_code,
            transitions,
            run_id=self.run_id,
            guardrails=self.guardrails,
        )
        if effective_code_length(candidate) >= effective_code_length(self.model_code):
            return False
        result = verify_model_code(
            candidate,
            transitions,
            timeout_sec=self.sandbox_timeout_sec,
        )
        if not result.passed:
            return False
        self._commit_model(candidate)
        return True

    async def step_and_learn(self, action: str) -> StepOutcome:
        """Predict via sandboxed world model, execute in env, and self-patch on mismatch."""
        current_state = self.env.get_state()
        predicted_state = predict_with_model(
            self.model_code,
            current_state,
            action,
            timeout_sec=self.sandbox_timeout_sec,
        )

        actual_state = self.env.step(action)
        self.store.log_transition(current_state, action, actual_state)
        transitions = self.store.get_all_transitions()

        if predicted_state == actual_state:
            return StepOutcome(
                action=action,
                predicted_state=predicted_state,
                actual_state=actual_state,
                prediction_matched=True,
                patched=False,
                patch_attempts=0,
                mdl_refactored=False,
                model_version=self.model_version,
                model_path=str(self.model_path),
                transition_count=len(transitions),
                goal_reached=self.env.is_goal_reached(),
                diagnostics={"verified_transitions": len(transitions)},
            )

        diff_report = f"Action={action} | Predicted={predicted_state} | Actual={actual_state}"
        patch_run_key = f"{self.run_id}:patch:{self.model_version}:{len(transitions)}"

        for attempt in range(1, self.max_patch_retries + 1):
            candidate_code = await self.patcher.propose_patch(
                self.model_code,
                transitions,
                diff_report,
                run_id=self.run_id,
                guardrails=self.guardrails,
                attempt=attempt,
            )
            self.guardrails.check_and_record_state(
                patch_run_key,
                {"candidate_hash": compute_state_hash(candidate_code)},
            )
            result = verify_model_code(
                candidate_code,
                transitions,
                timeout_sec=self.sandbox_timeout_sec,
            )
            if result.passed:
                self._commit_model(candidate_code)
                refactored = False
                if (
                    self.mdl_refactor_interval > 0
                    and len(transitions) % self.mdl_refactor_interval == 0
                ):
                    refactored = await self._try_mdl_refactor(transitions)
                return StepOutcome(
                    action=action,
                    predicted_state=predicted_state,
                    actual_state=actual_state,
                    prediction_matched=False,
                    patched=True,
                    patch_attempts=attempt,
                    mdl_refactored=refactored,
                    model_version=self.model_version,
                    model_path=str(self.model_path),
                    transition_count=len(transitions),
                    goal_reached=self.env.is_goal_reached(),
                    diagnostics={
                        "verified_transitions": result.total_count,
                        "mdl_refactored": refactored,
                    },
                )
            diff_report = result.first_failure_diff

        raise ModelPatchFailedError(
            f"World model patch failed after {self.max_patch_retries} retries: {diff_report}"
        )