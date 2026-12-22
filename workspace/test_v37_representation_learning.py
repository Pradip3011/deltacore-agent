"""V3.7 controlled representation learning diagnostic; no model commits."""
import copy
import itertools

from app.world_model.feature_discovery import discover_features
from app.world_model.observation_discovery import ObservationDiscovery
from app.world_model.representation_expansion import RepresentationExpansion
from app.world_model.expression_synthesis import synthesize_hypothesis_pool
from app.world_model.verifier import verify_model_code

ORIGINAL_MODEL = '''
def predict_next_state(state, action):
    return {"allowed": state["load"] <= state["capacity"]}

def is_goal_reached(state):
    return state["allowed"]
'''


def observation(load, capacity, authorized, region):
    return {
        "state": {"load": load, "capacity": capacity,
                  "context": {"authorized": authorized, "region": region}},
        "action": "CHECK",
        "next_state": {"allowed": load <= capacity and authorized},
    }


def accuracy(code, rows):
    correct = 0
    for row in rows:
        result = verify_model_code(code, [copy.deepcopy(row)], timeout_sec=5)
        if result.passed is True and not result.timed_out and result.passed_count == result.total_count == 1:
            correct += 1
    return correct


def main():
    print("===== DELTACORE V3.7 REPRESENTATION LEARNING =====")
    print("\n===== STAGE 0: MODEL CONTRACT PREFLIGHT =====")
    for load, capacity in [(3, 10), (12, 10), (10, 10)]:
        result = verify_model_code(ORIGINAL_MODEL, [observation(load, capacity, True, "north")], timeout_sec=5)
        assert result.passed is True and not result.timed_out and result.passed_count == result.total_count == 1, repr(result)
    print("[PASS] Model contract")
    history = [observation(*args) for args in itertools.product((1,3,5,7), (4,6,10), (False,True), ("north","south"))]
    holdout = [observation(*args) for args in itertools.product((8,12,20), (9,12,18), (False,True), ("east","west"))]
    frozen_history, frozen_holdout = copy.deepcopy(history), copy.deepcopy(holdout)
    print("\n===== STAGE 1: BASELINE =====")
    baseline_train, baseline_holdout = accuracy(ORIGINAL_MODEL, history), accuracy(ORIGINAL_MODEL, holdout)
    print("Training:", baseline_train, "/", len(history))
    print("Holdout:", baseline_holdout, "/", len(holdout))
    assert baseline_train == 30 and baseline_holdout == 26, "Unexpected baseline; inspect verifier"
    print("\n===== STAGE 2: INSUFFICIENCY =====")
    initial = discover_features(history, "allowed")
    print("Reason:", initial.reason, "Excluded:", initial.excluded_fields, "Groups:", len(initial.conflicting_groups))
    assert initial.reason == "conflicting_observations" and initial.conflicting_groups
    print("\n===== STAGE 3: EXPANSION =====")
    expanded = RepresentationExpansion(ObservationDiscovery(), authorize=lambda candidate: True).expand(history, "allowed")
    print("Reason:", expanded.reason)
    assert expanded.expanded
    field = expanded.field
    print("Path:", field.path, "Field:", field.name)
    print("Conflicting pairs:", expanded.conflicting_pairs_before, "->", expanded.conflicting_pairs_after)
    assert field.path == ("context", "authorized") and expanded.conflicting_pairs_after == 0
    training = list(copy.deepcopy(expanded.history))
    frozen_training = copy.deepcopy(training)
    print("\n===== STAGE 4: SYMBOLIC SYNTHESIS =====")
    synthesis = synthesize_hypothesis_pool(ORIGINAL_MODEL, training, max_candidates=32, max_hypotheses=8, max_expressions=8192, max_seconds=120, sandbox_timeout_sec=5)
    print("Reason:", synthesis.reason, "Tested:", synthesis.tested, "Accepted:", len(synthesis.candidates), "Seconds:", synthesis.elapsed_sec)
    if not synthesis.candidates:
        for entry in synthesis.audit[:5]:
            print("Rejected candidate:", entry)
        raise AssertionError("No verified candidate")
    selected = synthesis.candidates[0]
    print("Selected before holdout evaluation:\n", selected)
    assert field.name in selected
    print("\n===== STAGE 5: HOLDOUT =====")
    expanded_holdout = copy.deepcopy(holdout)
    for row in expanded_holdout:
        row["state"] = field.apply(row["state"])
    learned_train, learned_holdout = accuracy(selected, training), accuracy(selected, expanded_holdout)
    print("Learned training:", learned_train, "/", len(training))
    print("Learned holdout:", learned_holdout, "/", len(holdout))
    for index, code in enumerate(synthesis.candidates, 1):
        print("Candidate", index, "training:", accuracy(code, training), "holdout:", accuracy(code, expanded_holdout))
        print(code)
    print("\n===== STAGE 6: EVIDENCE INTEGRITY =====")
    assert history == frozen_history and holdout == frozen_holdout and training == frozen_training
    for original, enriched in zip(history, training):
        assert original["next_state"] == enriched["next_state"] and original["action"] == enriched["action"]
        assert field.name not in original["state"]
        assert {k:v for k,v in enriched["state"].items() if k != field.name} == original["state"]
    print("Historical and holdout evidence preserved: True")
    print("\n===== FINAL SUMMARY =====")
    print("Baseline training:", baseline_train, "/", len(history))
    print("Learned training:", learned_train, "/", len(history))
    print("Baseline holdout:", baseline_holdout, "/", len(holdout))
    print("Learned holdout:", learned_holdout, "/", len(holdout))
    print("Core modifications: 0; Model commits: 0")
    assert learned_train == len(training) and learned_holdout == len(holdout), "Selected candidate did not generalize"
    print("[PASS] V3.7 AUTONOMOUS REPRESENTATION LEARNING")


if __name__ == "__main__":
    main()
