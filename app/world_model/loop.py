"""Main Execute -> Compare -> Patch -> Verify orchestration loop."""

from __future__ import annotations

import ast
import hashlib
import math
import copy
import json
import uuid
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, Callable, Iterable, Mapping
from types import MappingProxyType
from app.world_model.semantic_normalizer import state_in_domain

from app.core.guardrails import GuardrailEngine, LoopDetectedError, compute_state_hash
from app.envs.base_env import BaseEnvironment
from app.world_model.contract import NAIVE_WORLD_MODEL_CODE
from app.world_model.patcher import ModelPatcher, effective_code_length
from app.world_model.symbolic_search import search_hypotheses
from app.world_model.verifier import predict_with_model, verify_model_code
from app.world_model.model_registry import ModelRegistry, ModelRegistryError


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
        semantic_domain: Mapping[str, str] | None = None,
        model_registry: ModelRegistry | None = None,
        legacy_model_path: str | Path | None = None,
        legacy_model_version: int | None = None,
        legacy_model_sha256: str | None = None,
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

        fields = dict(semantic_domain) if semantic_domain is not None else {}
        state_in_domain({}, fields)  # validate declared contract
        self._semantic_domain = MappingProxyType(fields)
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

        self.registry = model_registry
        self._persistence_blocked = False
        self.recovery_diagnostics = {"mode": "ephemeral", "verified_transitions": 0}
        legacy = (legacy_model_path, legacy_model_version, legacy_model_sha256)
        if model_registry is None:
            if any(v is not None for v in legacy):
                raise ValueError("Legacy adoption requires a registry")
            self.model_version = 1
            self.model_code = initial_model_code
            self.model_path = self._write_version(1, initial_model_code)
        else:
            if getattr(self.store, "db", None) is not model_registry.db or getattr(self.store, "env_id", None) != model_registry.env_id:
                raise ModelRegistryError("Registry and transition store must share database and environment")
            # Derived files are isolated even when environments share models_dir.
            scope = hashlib.sha256(model_registry.env_id.encode("utf-8")).hexdigest()
            self.models_dir = (self.models_dir / scope).resolve()
            self.models_dir.mkdir(parents=True, exist_ok=True)
            self._restore_model(initial_model_code, legacy)

    def _verify_snapshot(self, code, snapshot):
        history = list(snapshot.transitions)
        if not self._history_domain_ok(history):
            raise ModelRegistryError("Historical evidence outside semantic domain")
        if history:
            result = verify_model_code(code, copy.deepcopy(history), timeout_sec=self.sandbox_timeout_sec)
            if not self._verified(result, len(history)):
                raise ModelRegistryError("World model failed strict historical replay")
        else:
            # Empty history is a trusted bootstrap, not a learned model.
            compile(code, "<world_model_bootstrap>", "exec")

    def _assert_evidence_prefix(self, record, snapshot):
        # Registry fingerprints raw stored rows, not just decoded transitions.
        with self.registry.db.connection() as conn:
            conn.execute("BEGIN")
            current = self.registry._snapshot(conn)
            rows = conn.execute("SELECT id,step_index,state_json,action,next_state_json,state_hash "
                                "FROM state_transitions WHERE env_id=? ORDER BY step_index,id LIMIT ?",
                                (self.registry.env_id, record.evidence_count)).fetchall()
        digest = hashlib.sha256(json.dumps([dict(r) for r in rows], sort_keys=True,
                                separators=(",", ":"), allow_nan=False).encode()).hexdigest()
        if (current.digest != snapshot.digest or len(rows) != record.evidence_count
                or digest != record.evidence_digest):
            raise ModelRegistryError("Committed evidence prefix changed")

    def _restore_model(self, initial_code, legacy):
        registry = self.registry
        record = registry.load()
        snapshot = registry.snapshot()
        if record is not None:
            if any(v is not None for v in legacy):
                raise ModelRegistryError("Legacy adoption cannot replace an active model")
            self._assert_evidence_prefix(record, snapshot)
            self._verify_snapshot(record.source, snapshot)
            mode = "recovered"
        else:
            path, version, expected_hash = legacy
            adopting = any(v is not None for v in legacy)
            if adopting:
                if path is None or type(version) is not int or version < 1 or not isinstance(expected_hash, str):
                    raise ModelRegistryError("Explicit legacy path, version and SHA256 required")
                raw = Path(path).read_bytes()
                if hashlib.sha256(raw).hexdigest() != expected_hash.lower():
                    raise ModelRegistryError("Legacy source hash mismatch")
                code = raw.decode("utf-8")
                mode = "legacy_adopted"
            else:
                if snapshot.count:
                    raise ModelRegistryError("Existing evidence requires explicit legacy adoption")
                code, version, mode = initial_code, 1, "initialized"
            self._verify_snapshot(code, snapshot)
            record = registry.activate(version=version, source=code, expected_version=None,
                verified_snapshot=snapshot, verified_source_hash=registry.source_hash(code), legacy=adopting)
        if registry.load() != record or registry.snapshot().digest != snapshot.digest:
            raise ModelRegistryError("Model or evidence changed during recovery")
        self.model_path = self._write_version(record.version, record.source)
        self.model_version, self.model_code = record.version, record.source
        self.recovery_diagnostics = {"mode": mode, "verified_transitions": snapshot.count,
                                     "sha256": record.sha256}

    def _assert_persistence_ready(self):
        if self._persistence_blocked:
            raise ModelRegistryError("Persistence failure requires controller recovery")
        if self.registry is not None:
            record = self.registry.load()
            if record is None or record.version != self.model_version or record.source != self.model_code:
                raise ModelRegistryError("Active model changed; controller recovery required")
            self._assert_evidence_prefix(record, self.registry.snapshot())

    @property
    def semantic_domain(self) -> Mapping[str, str]:
        return self._semantic_domain

    def _domain_ok(self, state: dict[str, Any]) -> bool:
        return not self._semantic_domain or state_in_domain(state, self._semantic_domain)

    def _history_domain_ok(self, history: list[dict[str, Any]]) -> bool:
        return not self._semantic_domain or all(
            self._domain_ok(row['state']) and self._domain_ok(row['next_state'])
            for row in history)

    def _write_version(self, version: int, code: str) -> Path:
        safe_version = max(1, int(version))
        candidate_path = (self.models_dir / f"world_model_v{safe_version}.py").resolve()
        if candidate_path.parent != self.models_dir:
            raise ValueError("Resolved model path escaped models_dir.")
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="" if self.registry is not None else None, dir=self.models_dir, delete=False) as handle:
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

    def _commit_model(self, code: str, verified_history=None) -> Path:
        version = self.model_version + 1
        if self.registry is not None:
            self._assert_persistence_ready()
            snapshot = self.registry.snapshot()
            if not snapshot.count or list(snapshot.transitions) != verified_history:
                raise ModelRegistryError("Evidence changed before activation")
            self._verify_snapshot(code, snapshot)
            # SQLite commits first; files are recoverable artifacts. If writing
            # fails, this instance cannot execute again until recovered.
            self._persistence_blocked = True
            self.registry.activate(version=version, source=code,
                expected_version=self.model_version, verified_snapshot=snapshot,
                verified_source_hash=self.registry.source_hash(code))
        path = self._write_version(version, code)
        self.model_version = version
        self.model_code = code
        self.model_path = path
        self._persistence_blocked = False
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
        self._commit_model(candidate, transitions)
        return True

    def run_active_learning(
        self, *,
        propose: Callable[[dict[str, Any]], Iterable[Any]],
        authorize: Callable[[Any], bool],
        execute: Callable[..., dict[str, Any]],
        authorize_commit: Callable[[str, list[dict[str, Any]]], bool] | None = None,
        max_hypotheses: int = 8,
        max_steps: int = 8,
        max_cost: float = 8.0,
        max_seconds: float = 60.0,
    ) -> dict[str, Any]:
        """Explicit V3.4 session; legacy step_and_learn remains unchanged.

        Single owner: do not run concurrently with other controller operations.
        Trusted execute must atomically check permissions and expected live state,
        honor timeout, and return the actual observation from self.env. No reset.
        An uncertain execution requires external reconciliation before reuse.
        A unique survivor is advisory unless explicitly authorized and replayed.
        The time limit is cooperative and applies to the active learner, not
        initial synthesis or final authorization/replay.
        """
        from app.world_model.expression_synthesis import synthesize_hypothesis_pool
        from app.world_model.feature_discovery import discover_features
        from app.world_model.hypothesis_pool import HypothesisPool
        from app.world_model.experiment_planner import ExperimentPlanner
        from app.world_model.active_learning import ActiveLearner
        from dataclasses import asdict

        self._assert_persistence_ready()
        if getattr(self, '_active_reconciliation_required', False):
            raise RuntimeError('Previous active execution requires reconciliation')
        if not all(callable(f) for f in (propose, authorize, execute)):
            raise ValueError('Trusted adapter callbacks required')
        if authorize_commit is not None and not callable(authorize_commit):
            raise ValueError('Invalid commit policy')
        if type(max_hypotheses) is not int or not 2 <= max_hypotheses <= 16:
            raise ValueError('Expected 2..16 hypotheses')
        if type(max_steps) is not int or not 1 <= max_steps <= 32:
            raise ValueError('Invalid step budget')
        if type(max_cost) not in (int, float) or not 1e-12 <= max_cost <= 1e12:
            raise ValueError('Invalid cost budget')
        if type(max_seconds) not in (int, float) or not 1e-12 <= max_seconds <= 300:
            raise ValueError('Invalid time budget')
        history = self.store.get_all_transitions()
        report = {'reason': 'no_evidence', 'committed': False,
                  'model_version': self.model_version, 'feature_discovery': {},
                  'semantic_domain': dict(self._semantic_domain)}
        audit_path = self.models_dir / f"active_learning_{uuid.uuid4().hex}.jsonl"
        report['audit_path'] = str(audit_path)
        def audit(event, **data):
            with audit_path.open('a', encoding='utf-8') as handle:
                handle.write(json.dumps({'event': event, **data}, ensure_ascii=False, allow_nan=False) + '\n')
                handle.flush()
                os.fsync(handle.fileno())
        def finish(reason):
            report.update(reason=reason, model_version=self.model_version)
            audit('summary', **report)
            return report
        if not history:
            return finish('no_evidence')
        if len(history) > 256:
            return finish('history_budget')
        if not self._history_domain_ok(history) or not self._domain_ok(self.env.get_state()):
            return finish('domain_violation')
        original = self.model_code
        # Advisory diagnostics only: scalar projection conflicts are not proof
        # that the full observable state is insufficient.
        keys = sorted(k for k,v in history[0]['next_state'].items()
                      if type(k) is str and type(v) is bool)[:8]
        for key in keys:
            if all(type(r['next_state'].get(key)) is bool for r in history):
                discovery = discover_features(history, key)
                report['feature_discovery'][key] = asdict(discovery)
        # Keep old injected synthesis adapters compatible when disabled.
        semantic_options = {"semantic_domain": self._semantic_domain} if self._semantic_domain else {}
        search = synthesize_hypothesis_pool(original, history,
                    max_hypotheses=max_hypotheses-1,
                    max_candidates=self.symbolic_max_candidates,
                    max_seconds=self.symbolic_max_seconds,
                    sandbox_timeout_sec=self.sandbox_timeout_sec,
                    verifier=verify_model_code, **semantic_options)
        audit('synthesis', **asdict(search))
        report['synthesis_reason'] = search.reason
        pool = HypothesisPool(max_hypotheses=max_hypotheses,
                    max_seconds=self.symbolic_max_seconds,
                    sandbox_timeout_sec=self.sandbox_timeout_sec,
                    verifier=verify_model_code, predictor=predict_with_model, **semantic_options)
        update = pool.update([original, *search.candidates], history)
        audit('initial_pool', **asdict(update))
        if update.reason == 'domain_violation':
            return finish('domain_violation')
        if update.reason != 'complete' or update.unresolved:
            return finish('verification_incomplete')
        if len(pool.hypotheses) < 2:
            return finish('insufficient_hypotheses')
        planner = ExperimentPlanner(pool, authorize=authorize,
                                    max_cost=max_cost)
        def execute_and_record(proposal, *, timeout_sec):
            if type(proposal.action) is not str:
                raise ValueError('Controller requires string actions')
            if self.env.get_state() != proposal.state or authorize(copy.deepcopy(proposal)) is not True:
                raise RuntimeError('Stale or denied execution')
            if not self._domain_ok(proposal.state):
                raise ValueError('Experiment state outside semantic domain')
            audit('execution_intent', proposal=asdict(proposal))
            self._active_reconciliation_required = True
            actual = execute(copy.deepcopy(proposal), timeout_sec=timeout_sec)
            if type(actual) is not dict:
                raise ValueError('Invalid observation')
            self.store.log_transition(proposal.state, proposal.action, actual)
            audit('observation', state=proposal.state, action=proposal.action, next_state=actual)
            self._active_reconciliation_required = False
            return actual
        learner = ActiveLearner(planner, get_state=self.env.get_state,
                    propose=propose, execute=execute_and_record, authorize=authorize,
                    max_steps=max_steps, max_cost=max_cost, max_seconds=max_seconds)
        result = learner.run(history)
        audit('learning_result', **asdict(result))
        report.update(attempted=result.attempted, reserved_cost=result.reserved_cost,
                      surviving_hypotheses=result.hypothesis_ids,
                      observations=len(result.steps))
        if result.uncertain_experiment is not None:
            self._active_reconciliation_required = True
            return finish('execution_uncertain')
        if not self._history_domain_ok(self.store.get_all_transitions()) or not self._domain_ok(self.env.get_state()):
            return finish('domain_violation')
        if result.reason != 'single_survivor' or not result.steps or len(pool.hypotheses) != 1:
            return finish(result.reason)
        candidate = pool.hypotheses[0].code
        full_history = self.store.get_all_transitions()
        if full_history != list(result.history) or self.model_code != original:
            return finish('history_or_model_changed')
        if compute_hypothesis_hash(candidate) == compute_hypothesis_hash(original):
            return finish('original_survives')
        if authorize_commit is None or authorize_commit(candidate, copy.deepcopy(full_history)) is not True:
            return finish('commit_not_authorized')
        verified = verify_model_code(candidate, copy.deepcopy(full_history), timeout_sec=self.sandbox_timeout_sec)
        if not self._verified(verified, len(full_history)):
            return finish('controller_verification_failed')
        if self.store.get_all_transitions() != full_history or self.model_code != original:
            return finish('history_or_model_changed')
        if not self._history_domain_ok(full_history) or not self._domain_ok(self.env.get_state()):
            return finish('domain_violation')
        audit('commit_authorized', candidate_hash=compute_hypothesis_hash(candidate),
              verified_transitions=len(full_history))
        self._commit_model(candidate, full_history)
        report['committed'] = True
        return finish('committed')

    async def step_and_learn(self, action: str) -> StepOutcome:
        """Predict via sandboxed world model, execute in env, and self-patch on mismatch."""
        self._assert_persistence_ready()
        if getattr(self, "_active_reconciliation_required", False):
            raise RuntimeError("Previous active execution requires reconciliation")
        current_state = self.env.get_state()
        if not self._domain_ok(current_state) or not self._history_domain_ok(self.store.get_all_transitions()):
            raise ValueError("State or history outside semantic domain")
        predicted_state = predict_with_model(
            self.model_code,
            current_state,
            action,
            timeout_sec=self.sandbox_timeout_sec,
        )

        if not self._domain_ok(predicted_state):
            raise ValueError("Prediction outside semantic domain")
        actual_state = self.env.step(action)
        self.store.log_transition(current_state, action, actual_state)
        transitions = self.store.get_all_transitions()
        if not self._domain_ok(actual_state) or not self._history_domain_ok(transitions):
            raise ValueError("Observed transition outside semantic domain; evidence retained")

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
                    self._commit_model(search.code, transitions)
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
                self._commit_model(candidate_code, transitions)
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
