
"""
=========================================================
DeltaCore V3.5.1
Domain-Aware Active Learning Comparative Diagnostic
=========================================================

Objectives
----------
- Compare finite-number and positive-integer reasoning.
- Measure semantic hypothesis consolidation.
- Preserve historical evidence.
- Prevent unauthorized model commitment.
- Reuse recorded real-world observations.

External API calls: 0
LLM provider access: 0
Core modifications: 0
=========================================================
"""

from __future__ import annotations

import copy
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))

from app.world_model.loop import (
    PredictionErrorController,
    InMemoryTransitionStore,
)

from app.world_model.experiment_planner import (
    ExperimentProposal,
)

from app.world_model.semantic_normalizer import (
    semantic_identity,
    state_in_domain,
)


# =========================================================
# CONFIGURATION
# =========================================================

EVIDENCE = Path(
    "workspace/real-world-v33-b-iyzf4ptv"
)

FINITE_DOMAIN = {
    "page": "finite_number",
    "last_page": "finite_number",
    "per_page": "finite_number",
    "has_next": "bool",
}

INTEGER_DOMAIN = {
    "page": "positive_integer",
    "last_page": "positive_integer",
    "per_page": "positive_integer",
    "has_next": "bool",
}


# =========================================================
# PROVIDER ACCESS GUARD
# =========================================================

class NoProvider:

    def __getattr__(self, name):

        raise AssertionError(
            f"Unexpected provider access: {name}"
        )


# =========================================================
# OFFLINE REPLAY ENVIRONMENT
# =========================================================

class ReplayEnvironment:

    def __init__(self, observation, domain):

        self.observation = copy.deepcopy(
            observation
        )

        self.state = copy.deepcopy(
            observation["state"]
        )

        self.domain = dict(domain)
        self.calls = 0

        assert state_in_domain(
            self.state,
            self.domain,
        )

    def get_state(self):

        return copy.deepcopy(
            self.state
        )

    def step(self, action):

        assert self.calls == 0

        assert (
            action == self.observation["action"]
        )

        assert (
            self.state
            == self.observation["state"]
        )

        next_state = copy.deepcopy(
            self.observation["next_state"]
        )

        assert state_in_domain(
            next_state,
            self.domain,
        )

        self.calls += 1
        self.state = next_state

        return self.get_state()

    def is_goal_reached(self):

        return False


# =========================================================
# EVIDENCE LOADING
# =========================================================

def load_evidence():

    training = json.loads(
        (EVIDENCE / "training.json").read_text(
            encoding="utf-8"
        )
    )

    holdout = json.loads(
        (EVIDENCE / "holdout.json").read_text(
            encoding="utf-8"
        )
    )

    original = (
        EVIDENCE / "initial.py"
    ).read_text(
        encoding="utf-8"
    )

    assert len(training) == 4
    assert len(holdout) == 8

    return training, holdout, original


# =========================================================
# DOMAIN VALIDATION
# =========================================================

def validate_evidence(rows, domain):

    for index, row in enumerate(rows):

        assert state_in_domain(
            row["state"],
            domain,
        ), f"Invalid input domain: row {index}"

        assert state_in_domain(
            row["next_state"],
            domain,
        ), f"Invalid output domain: row {index}"


# =========================================================
# DIRECT SEMANTIC EQUIVALENCE TEST
# =========================================================

def model(expression):

    return (
        "def predict_next_state(state, action):\n"
        f"    return {{**state, 'has_next': {expression}}}\n\n"
        "def is_goal_reached(state):\n"
        "    return not state['has_next']\n"
    )


def verify_semantic_equivalence():

    h1 = model(
        "state['last_page'] != state['page'] "
        "or state['per_page'] == 1"
    )

    h2 = model(
        "state['last_page'] != state['page'] "
        "or state['per_page'] <= 1"
    )

    finite_h1 = semantic_identity(
        h1,
        FINITE_DOMAIN,
    )

    finite_h2 = semantic_identity(
        h2,
        FINITE_DOMAIN,
    )

    integer_h1 = semantic_identity(
        h1,
        INTEGER_DOMAIN,
    )

    integer_h2 = semantic_identity(
        h2,
        INTEGER_DOMAIN,
    )

    finite_equivalent = (
        finite_h1.fingerprint
        == finite_h2.fingerprint
    )

    integer_equivalent = (
        integer_h1.fingerprint
        == integer_h2.fingerprint
    )

    assert finite_equivalent is False
    assert integer_equivalent is True

    assert (
        integer_h1.structural_fingerprint
        != integer_h2.structural_fingerprint
    )

    print("\n===== SEMANTIC EQUIVALENCE =====")

    print(
        "Finite-number equivalent:",
        finite_equivalent,
    )

    print(
        "Positive-integer equivalent:",
        integer_equivalent,
    )

    return {
        "finite_equivalent": finite_equivalent,
        "positive_integer_equivalent": integer_equivalent,
    }


# =========================================================
# ACTIVE LEARNING SESSION
# =========================================================

def run_session(
    name,
    domain,
    training,
    observation,
    original,
    root,
):

    print(f"\n===== SESSION: {name} =====")

    validate_evidence(
        training + [observation],
        domain,
    )

    env = ReplayEnvironment(
        observation,
        domain,
    )

    store = InMemoryTransitionStore()

    for row in training:

        store.log_transition(
            copy.deepcopy(row["state"]),
            row["action"],
            copy.deepcopy(row["next_state"]),
        )

    before = copy.deepcopy(
        store.get_all_transitions()
    )

    out = root / name
    out.mkdir(parents=True, exist_ok=True)

    controller = PredictionErrorController(
    env=env,
    patcher=NoProvider(),
    guardrails=NoProvider(),
    models_dir=out / "models",
    transition_store=store,
    initial_model_code=original,
    symbolic_enabled=True,
    llm_fallback_enabled=False,
    semantic_domain=domain,
)

    assert dict(controller.semantic_domain) == domain

    # =====================================================
    # EXPERIMENT PROPOSAL
    # =====================================================

    def propose(state):

        if env.calls:
            return []

        assert state_in_domain(
            state,
            domain,
        )

        return [
            ExperimentProposal(
                "recorded-counterexample",
                state,
                observation["action"],
            )
        ]

    # =====================================================
    # AUTHORIZATION
    # =====================================================

    def authorize(proposal):

        return (
            env.calls == 0
            and proposal.state == env.get_state()
            and proposal.action == observation["action"]
            and proposal.cost == 1
            and state_in_domain(
                proposal.state,
                domain,
            )
        )

    # =====================================================
    # CONTROLLED EXECUTION
    # =====================================================

    def execute(proposal, *, timeout_sec):

        assert timeout_sec > 0
        assert authorize(proposal)

        return env.step(
            proposal.action
        )

    # =====================================================
    # ACTIVE LEARNING
    # =====================================================

    report = controller.run_active_learning(
    propose=propose,
    authorize=authorize,
    execute=execute,
    authorize_commit=lambda code, history: False,
    max_hypotheses=9,
    max_steps=1,
    max_cost=1,
    max_seconds=60,
)

    assert report["semantic_domain"] == domain

    history = store.get_all_transitions()

    # =====================================================
    # SAFETY ASSERTIONS
    # =====================================================

    assert history[:len(before)] == before

    assert controller.model_code == original
    assert controller.model_version == 1

    assert report["committed"] is False

    assert env.calls <= 1

    assert len(history) == (
        len(before) + env.calls
    )

    validate_evidence(
        history,
        domain,
    )

    result = {
        "session": name,
        "domain": domain,
        "report": report,
        "experiments_executed": env.calls,
        "history_count": len(history),
        "historical_evidence_preserved": True,
        "original_model_unchanged": True,
        "model_committed": False,
        "external_api_calls": 0,
    }

    print(
        json.dumps(
            result,
            indent=2,
            default=str,
        )
    )

    (out / "diagnostic_report.json").write_text(
        json.dumps(
            result,
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )

    return result


# =========================================================
# MAIN DIAGNOSTIC
# =========================================================

def main():

    training, holdout, original = (
        load_evidence()
    )

    original_training = copy.deepcopy(
        training
    )

    original_holdout = copy.deepcopy(
        holdout
    )

    # Previously observed counterexample.
    # This is NOT fresh independent holdout evidence.

    observation = copy.deepcopy(
        holdout[3]
    )

    root = Path(
        tempfile.mkdtemp(
            prefix="active-pagination-v35-",
            dir="workspace",
        )
    )

    equivalence = (
        verify_semantic_equivalence()
    )

    control = run_session(
        name="finite_number_control",
        domain=FINITE_DOMAIN,
        training=copy.deepcopy(training),
        observation=copy.deepcopy(observation),
        original=original,
        root=root,
    )

    treatment = run_session(
        name="positive_integer_v35",
        domain=INTEGER_DOMAIN,
        training=copy.deepcopy(training),
        observation=copy.deepcopy(observation),
        original=original,
        root=root,
    )

    assert training == original_training
    assert holdout == original_holdout

    comparison = {
        "semantic_equivalence": equivalence,
        "control": control,
        "treatment": treatment,
        "original_evidence_preserved": True,
        "core_modifications": 0,
        "external_api_calls": 0,
        "fresh_holdout_validation": False,
    }

    (root / "comparison_report.json").write_text(
        json.dumps(
            comparison,
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )

    print("\n===== COMPARATIVE RESULTS =====")

    print(
        "Control report:",
        json.dumps(
            control["report"],
            indent=2,
            default=str,
        ),
    )

    print(
        "V3.5.1 report:",
        json.dumps(
            treatment["report"],
            indent=2,
            default=str,
        ),
    )

    print("\n===== FINAL SAFETY CHECKS =====")

    print("Original evidence preserved: True")
    print("Original models unchanged: True")
    print("Unauthorized commits: 0")
    print("External API calls: 0")
    print("Core modifications: 0")
    print("Fresh holdout validation: False")
    print("Evidence directory:", root)

    print("\nDIAGNOSTIC COMPLETE")


if __name__ == "__main__":
    main()
