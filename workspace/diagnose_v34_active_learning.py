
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
from app.world_model.experiment_planner import ExperimentProposal


class NoProvider:
    def __getattr__(self, name):
        raise AssertionError(f"Unexpected provider access: {name}")


class ReplayEnvironment:
    def __init__(self, observation):
        self.observation = copy.deepcopy(observation)
        self.state = copy.deepcopy(observation["state"])
        self.calls = 0

    def get_state(self):
        return copy.deepcopy(self.state)

    def step(self, action):
        assert self.calls == 0
        assert action == self.observation["action"]
        assert self.state == self.observation["state"]

        self.calls += 1
        self.state = copy.deepcopy(
            self.observation["next_state"]
        )
        return self.get_state()

    def is_goal_reached(self):
        return False


def main():
    evidence = Path(
        "workspace/real-world-v33-b-iyzf4ptv"
    )

    training = json.loads(
        (evidence / "training.json").read_text(encoding="utf-8")
    )

    holdout = json.loads(
        (evidence / "holdout.json").read_text(encoding="utf-8")
    )

    original = (evidence / "initial.py").read_text(
        encoding="utf-8"
    )

    # Previously observed counterexample.
    # Diagnostic only; not a fresh holdout.
    observation = holdout[3]

    env = ReplayEnvironment(observation)
    store = InMemoryTransitionStore()

    for row in training:
        store.log_transition(
            row["state"],
            row["action"],
            row["next_state"],
        )

    before = copy.deepcopy(store.get_all_transitions())

    out = Path(tempfile.mkdtemp(
        prefix="active-pagination-diagnostic-",
        dir="workspace",
    ))

    controller = PredictionErrorController(
        env=env,
        patcher=NoProvider(),
        guardrails=NoProvider(),
        models_dir=out / "models",
        transition_store=store,
        initial_model_code=original,
        symbolic_enabled=True,
        llm_fallback_enabled=False,
    )

    def propose(state):
        if env.calls:
            return []

        return [
            ExperimentProposal(
                "recorded-counterexample",
                state,
                observation["action"],
            )
        ]

    def authorize(proposal):
        return (
            env.calls == 0
            and proposal.state == env.get_state()
            and proposal.action == observation["action"]
            and proposal.cost == 1
        )

    def execute(proposal, *, timeout_sec):
        assert timeout_sec > 0
        assert authorize(proposal)
        return env.step(proposal.action)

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

    history = store.get_all_transitions()

    assert history[:len(before)] == before
    assert controller.model_code == original
    assert controller.model_version == 1
    assert report["committed"] is False

    print("\n===== ACTIVE LEARNING REPORT =====")
    print(json.dumps(report, indent=2, default=str))

    print("\n===== SAFETY CHECKS =====")
    print("Historical evidence preserved: True")
    print("Original model unchanged: True")
    print("Model committed: False")
    print("Experiments executed:", env.calls)
    print("History count:", len(history))
    print("External API calls: 0")

    (out / "diagnostic_report.json").write_text(
        json.dumps(report, indent=2, default=str),
        encoding="utf-8",
    )

    print("Evidence directory:", out)


if __name__ == "__main__":
    main()
