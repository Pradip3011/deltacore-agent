import copy
import json
import sys
from pathlib import Path
from dataclasses import asdict

sys.path.insert(0, str(Path.cwd()))

from app.world_model.feature_discovery import discover_features
from app.world_model.expression_synthesis import (
    synthesize_hypotheses,
    synthesize_hypothesis_pool,
)
from app.world_model.verifier import verify_model_code


def main():
    evidence = Path(
        "workspace/real-world-v33-b-iyzf4ptv"
    )

    training = json.loads(
        (evidence / "training.json").read_text(encoding="utf-8")
    )

    original = (evidence / "initial.py").read_text(
        encoding="utf-8"
    )

    before = copy.deepcopy(training)

    print("\n===== FEATURE DISCOVERY =====")

    discovery = discover_features(
        training,
        target_key="has_next",
    )

    print(json.dumps(asdict(discovery), indent=2))

    print("\n===== EXPRESSION SYNTHESIS =====")

    result = synthesize_hypotheses(
        original,
        training,
        max_candidates=32,
        max_seconds=20.0,
    )

    print("Reason:", result.reason)
    print("Candidates tested:", result.tested)
    print("Discovered model:\n", result.code)

    print("\n===== HYPOTHESIS POOL =====")

    pool = synthesize_hypothesis_pool(
        original,
        training,
        max_candidates=32,
        max_seconds=20.0,
        max_hypotheses=8,
    )

    print(json.dumps(asdict(pool), indent=2, default=str))

    if result.code:
        holdout = json.loads(
            (evidence / "holdout.json").read_text(
                encoding="utf-8"
            )
        )

        print("\n===== HISTORICAL VERIFICATION =====")

        history = verify_model_code(
            result.code,
            training,
            timeout_sec=15.0,
        )

        print(history)

        print("\n===== INDEPENDENT HOLDOUT =====")

        validation = verify_model_code(
            result.code,
            holdout,
            timeout_sec=15.0,
        )

        print(validation)

    else:
        print("\nNo verified expression discovered.")

    assert training == before, "Training evidence modified"

    print("\n===== DIAGNOSTIC COMPLETE =====")
    print("Training evidence unchanged: True")
    print("External API calls: 0")
    print("Model committed: False")


if __name__ == "__main__":
    main()
