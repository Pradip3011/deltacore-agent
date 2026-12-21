"""Main Execute -> Compare -> Patch -> Verify orchestration loop."""

from __future__ import annotations

import ast
import math
import copy
import json
import uuid
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from app.core.guardrails import GuardrailEngine, LoopDetectedError, compute_state_hash
from app.envs.base_env import BaseEnvironment
from app.world_model.contract import NAIVE_WORLD_MODEL_CODE
from app.world_model.patcher import ModelPatcher, effective_code_length
from app.world_model.symbolic_search import search_hypotheses
from app.world_model.verifier import predict_with_model, verify_model_code


def compute_hypothesis_hash(code: str) -> str:
    """Structural identity, ignoring formatting and comments, not semantic equivalence."""
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError):
        # Invalid candidates still go through the existing verifier and audit.
        return compute_state_hash({"kind": "invalid_source", "source": code})
    return compute_state_hash({"kind": "python_ast", "tree": ast.dump(tree, include_attributes=False)})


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
        symbolic_enabled: bool = False,
        symbolic_max_candidates: int = 32,
        symbolic_max_seconds: float = 20.0,
        llm_fallback_enabled: bool = True,
    ) -> None:
        if max_patch_retries < 1:
            raise ValueError("max_patch_retries must be at least 1.")
        if sandbox_timeout_sec <= 0:
            raise ValueError("sandbox_timeout_sec must be positive.")

        if not 1 <= symbolic_max_candidates <= 32:
            raise ValueError("symbolic_max_candidates must be between 1 and 32.")
        if not math.isfinite(symbolic_max_seconds) or symbolic_max_seconds <= 0:
            raise ValueError("symbolic_max_seconds must be finite and positive.")
        if not math.isfinite(sandbox_timeout_sec):
            raise ValueError("sandbox_timeout_sec must be finite.")
        self.symbolic_enabled = bool(symbolic_enabled)
        self.symbolic_max_candidates = symbolic_max_candidates
        self.symbolic_max_seconds = float(symbolic_max_seconds)
        self.llm_fallback_enabled = bool(llm_fallback_enabled)

        self.env = env
        self.patcher = patcher
        self.guardrails = guardrails
        self.models_dir = Path(models_dir).resolve()
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.store = transition_store if transition_store is not None else InMemoryTransitionStore()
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
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.models_dir, delete=False) as handle:
            temporary = Path(handle.name)
            try:
                handle.write(code)
                handle.flush()
                os.fsync(handle.fileno())
            except BaseException:
                handle.close()
                temporary.unlink(missing_ok=True)
                raise
        try:
            os.replace(temporary, candidate_path)
        finally:
            temporary.unlink(missing_ok=True)
        return candidate_path

    def _commit_model(self, code: str) -> Path:
        version = self.model_version + 1
        path = self._write_version(version, code)
        self.model_version = version
        self.model_code = code
        self.model_path = path
        return self.model_path

    @staticmethod
    def _verified(result, count: int) -> bool:
        return (result.passed is True and not result.timed_out
                and result.passed_count == result.total_count == count)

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
        if not self._verified(result, len(transitions)):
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
                diagnostics={"verified_transitions": 1, "full_history_replayed": False},
            )

        diff_report = f"Action={action} | Predicted={predicted_state} | Actual={actual_state}"
        original_diff = diff_report
        patch_run_key = f"{self.run_id}:patch:{self.model_version}:{len(transitions)}"
        rejected = []
        audit_path = self.models_dir / f"rejected_hypotheses_{uuid.uuid4().hex}.jsonl"

        def reject(attempt, candidate, reason, counterexample):
            row = {"attempt": attempt, "candidate_hash": compute_hypothesis_hash(candidate),
                   "source_hash": compute_state_hash(candidate),
                   "fingerprint_kind": "ast_v1",
                   "candidate_code": candidate, "reason": reason,
                   "source": "symbolic" if attempt == 0 else "llm",
                   "counterexample": counterexample}
            with audit_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            rejected.append(row)
            return json.dumps({"original_prediction_error": original_diff,
                "instruction": "Reject previous hypotheses. Produce a different candidate that resolves the counterexamples and preserves all historical transitions.",
                "rejected_hypotheses": rejected}, ensure_ascii=False)

        symbolic_diagnostics = {"symbolic_enabled": self.symbolic_enabled,
                                "symbolic_candidates_tested": 0}
        if self.symbolic_enabled:
            search = search_hypotheses(
                self.model_code, transitions,
                max_candidates=self.symbolic_max_candidates,
                max_seconds=self.symbolic_max_seconds,
                sandbox_timeout_sec=self.sandbox_timeout_sec,
                verifier=verify_model_code,
            )
            symbolic_path = self.models_dir / f"symbolic_hypotheses_{uuid.uuid4().hex}.jsonl"
            with symbolic_path.open("x", encoding="utf-8") as handle:
                for index, entry in enumerate(search.audit, 1):
                    row = {**entry, "attempt": index, "source": "symbolic",
                           "search_candidate_hash": entry["candidate_hash"],
                           "candidate_hash": compute_hypothesis_hash(entry["candidate_code"]),
                           "source_hash": compute_state_hash(entry["candidate_code"])}
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                handle.write(json.dumps({"event": "search_summary", "reason": search.reason,
                                         "tested": search.tested, "elapsed_sec": search.elapsed_sec}) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            symbolic_diagnostics.update({"symbolic_candidates_tested": search.tested,
                "symbolic_search_reason": search.reason,
                "symbolic_elapsed_sec": search.elapsed_sec,
                "symbolic_audit_path": str(symbolic_path)})
            if search.code is not None:
                # Search success is advisory; controller independently authorizes.
                result = verify_model_code(search.code, transitions,
                                           timeout_sec=self.sandbox_timeout_sec)
                if self._verified(result, len(transitions)):
                    self._commit_model(search.code)
                    # No provider call on a successful symbolic recovery, including MDL.
                    return StepOutcome(
                        action=action, predicted_state=predicted_state,
                        actual_state=actual_state, prediction_matched=False,
                        patched=True, patch_attempts=0, mdl_refactored=False,
                        model_version=self.model_version, model_path=str(self.model_path),
                        transition_count=len(transitions), goal_reached=self.env.is_goal_reached(),
                        diagnostics={**symbolic_diagnostics, "correction_source": "symbolic",
                                     "verified_transitions": result.total_count,
                                     "full_history_replayed": True, "mdl_refactored": False,
                                     "rejected_hypothesis_count": sum(not r["passed"] for r in search.audit),
                                     "rejection_audit_path": None},
                    )
                symbolic_diagnostics["symbolic_search_reason"] = "controller_verification_failed"
                diff_report = reject(0, search.code, "symbolic_controller_verification_failed",
                                     result.first_failure_diff or "Strict controller verification failed.")
        if not self.llm_fallback_enabled:
            raise ModelPatchFailedError(
                f"No verified symbolic correction; LLM fallback disabled; diagnostics={symbolic_diagnostics}"
            )

        for attempt in range(1, self.max_patch_retries + 1):
            candidate_code = await self.patcher.propose_patch(
                self.model_code,
                transitions,
                diff_report,
                run_id=self.run_id,
                guardrails=self.guardrails,
                attempt=attempt,
            )
            try:
                self.guardrails.check_and_record_state(
                    patch_run_key,
                    {"candidate_hash": compute_hypothesis_hash(candidate_code)},
                )
            except LoopDetectedError:
                diff_report = reject(attempt, candidate_code, "duplicate_candidate",
                                     "Previously rejected structural hypothesis repeated; formatting-only changes do not count as a new hypothesis. Not reverified.")
                continue
            result = verify_model_code(
                candidate_code,
                transitions,
                timeout_sec=self.sandbox_timeout_sec,
            )
            if self._verified(result, len(transitions)):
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
                        **symbolic_diagnostics,
                        "correction_source": "llm",
                        "verified_transitions": result.total_count,
                        "mdl_refactored": refactored,
                        "rejected_hypothesis_count": len(rejected),
                        "rejection_audit_path": str(audit_path) if rejected else None,
                    },
                )
            diff_report = reject(attempt, candidate_code, "verification_failed",
                result.first_failure_diff or
                f"Invalid verification result: passed={result.passed}, count={result.passed_count}/{result.total_count}, expected={len(transitions)}, timed_out={result.timed_out}")

        raise ModelPatchFailedError(
            f"World model patch failed after {self.max_patch_retries} attempts; rejected={len(rejected)}; audit={audit_path}"
        )
