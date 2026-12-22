"""Controlled sequential learning and retention diagnostic; no persistent adoption."""
from __future__ import annotations

import ast
import copy
import itertools

from app.world_model.observation_discovery import ObservationDiscovery
from app.world_model.representation_expansion import RepresentationExpansion
from app.world_model.expression_synthesis import synthesize_hypothesis_pool
from app.world_model.verifier import verify_model_code, predict_with_model

SEED = '''
def predict_next_state(state, action):
    return {"capacity_ok": False}

def is_goal_reached(state):
    return state["capacity_ok"]
'''


def old_row(load, capacity):
    return {"state": {"load": load, "capacity": capacity},
            "action": "CHECK", "next_state": {"capacity_ok": load <= capacity}}


def new_row(load, capacity, authorized, region):
    row = old_row(load, capacity)
    row["state"]["context"] = {"authorized": authorized, "region": region}
    row["next_state"]["allowed"] = load <= capacity and authorized
    return row


def accuracy(code, rows):
    correct = 0
    for row in rows:
        result = verify_model_code(code, [copy.deepcopy(row)], timeout_sec=5)
        correct += int(result.passed is True and not result.timed_out
                       and result.passed_count == result.total_count == 1)
    return correct


def learn(code, rows):
    result = synthesize_hypothesis_pool(code, rows, max_candidates=32,
        max_hypotheses=8, max_expressions=8192, max_seconds=120,
        sandbox_timeout_sec=5)
    print("Synthesis:", result.reason, "tested:", result.tested,
          "accepted:", len(result.candidates))
    if not result.candidates:
        print("Audit:", result.audit[:5])
        raise AssertionError("No verified candidate")
    return result.candidates[0]  # Fixed training-only selection.


def extend_output(code):
    # Diagnostic task-schema migration: reuse the learned capacity expression
    # as the initial authorization prediction, without supplying the new rule.
    tree = ast.parse(code)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
              and n.name == "predict_next_state")
    output = fn.body[0].value
    index = next(i for i, key in enumerate(output.keys)
                 if isinstance(key, ast.Constant) and key.value == "capacity_ok")
    output.keys.append(ast.Constant("allowed"))
    output.values.append(copy.deepcopy(output.values[index]))
    return ast.unparse(ast.fix_missing_locations(tree))


def project(rows, field):
    enriched = copy.deepcopy(rows)
    for row in enriched:
        row["state"] = field.apply(row["state"])
    return enriched


def main():
    print("===== DELTACORE V3.7 KNOWLEDGE RETENTION =====")
    old_train = [old_row(*p) for p in itertools.product((1,4,7,10), (2,4,8,10))]
    old_holdout = [old_row(*p) for p in itertools.product((11,15,21), (12,15,20))]
    new_train = [new_row(*p) for p in itertools.product((1,3,5,7), (4,6,10), (False,True), ("north","south"))]
    new_holdout = [new_row(*p) for p in itertools.product((8,12,20), (9,12,18), (False,True), ("east","west"))]
    # Old-task probes on the expanded representation. Authorization varies,
    # but the original capacity prediction must remain invariant.
    retention = [new_row(r["state"]["load"], r["state"]["capacity"], a, "retention")
                 for r in old_holdout for a in (False,True)]
    datasets = [old_train, old_holdout, new_train, new_holdout, retention]
    frozen = copy.deepcopy(datasets)

    print("\n===== STAGE 1: LEARN ORIGINAL TASK =====")
    old_model = learn(SEED, old_train)
    print(old_model)
    old_before = accuracy(old_model, old_holdout)
    print("Old training:", accuracy(old_model, old_train), "/", len(old_train))
    print("Old holdout before:", old_before, "/", len(old_holdout))
    assert accuracy(old_model, old_train) == len(old_train)
    assert old_before == len(old_holdout), "Original task did not generalize"

    print("\n===== STAGE 2: NEW TASK BASELINE =====")
    initial = extend_output(old_model)
    baseline = accuracy(initial, new_holdout)
    print("New joint holdout baseline:", baseline, "/", len(new_holdout))
    assert baseline < len(new_holdout)

    print("\n===== STAGE 3: DISCOVERY AND EXPANSION =====")
    expansion = RepresentationExpansion(ObservationDiscovery(),
        authorize=lambda candidate: True).expand(new_train, "allowed")
    print("Expansion:", expansion.reason, "conflicts:",
          expansion.conflicting_pairs_before, "->", expansion.conflicting_pairs_after)
    assert expansion.expanded, expansion.reason
    field = expansion.field
    assert field.path == ("context", "authorized")
    assert expansion.conflicting_pairs_after == 0
    training = list(copy.deepcopy(expansion.history))
    frozen_training = copy.deepcopy(training)

    print("\n===== STAGE 4: LEARN NEW TASK =====")
    learned = learn(initial, training)
    print("Selected before new holdout evaluation:\n", learned)
    assert field.name in learned
    assert accuracy(learned, training) == len(training)
    new_after = accuracy(learned, project(new_holdout, field))
    print("New joint holdout:", new_after, "/", len(new_holdout))
    assert new_after == len(new_holdout), "New task generalization failed"

    print("\n===== STAGE 5: FUNCTIONAL KNOWLEDGE RETENTION =====")
    old_after = 0
    for row in project(retention, field):
        predicted = predict_with_model(learned, copy.deepcopy(row["state"]), row["action"], timeout_sec=5)
        expected = row["next_state"]["capacity_ok"]
        old_after += int(type(predicted.get("capacity_ok")) is bool and predicted["capacity_ok"] == expected)
    print("Old task after expansion (paired authorization probes):", old_after, "/", len(retention))
    forgetting = 100 * (old_before / len(old_holdout) - old_after / len(retention))
    print("Forgetting (percentage points):", forgetting)
    assert old_after == len(retention)
    assert forgetting == 0
    assert accuracy(learned, project(retention, field)) == len(retention)

    print("\n===== STAGE 6: LEGACY REPRESENTATION =====")
    legacy = accuracy(old_model, old_holdout)
    print("Retained original model on raw legacy inputs:", legacy, "/", len(old_holdout))
    assert legacy == len(old_holdout)
    for row in old_holdout:
        try:
            field.apply(row["state"])
        except ValueError:
            pass
        else:
            raise AssertionError("Missing observation accepted")
    print("Missing authorization fails closed: True")
    print("Legacy routing: not integrated; original model tested separately")

    print("\n===== STAGE 7: EVIDENCE INTEGRITY =====")
    assert datasets == frozen and training == frozen_training
    for original, enriched in zip(new_train, training):
        assert original["next_state"] == enriched["next_state"]
        assert original["action"] == enriched["action"]
        assert {k:v for k,v in enriched["state"].items() if k != field.name} == original["state"]
    print("Historical evidence preserved: True")
    print("\n===== FINAL SUMMARY =====")
    print("Old holdout before:", old_before, "/", len(old_holdout))
    print("Old task after:", old_after, "/", len(retention))
    print("New holdout baseline:", baseline, "/", len(new_holdout))
    print("New holdout learned:", new_after, "/", len(new_holdout))
    print("Forgetting percentage points:", forgetting)
    print("Legacy model accuracy:", legacy, "/", len(old_holdout))
    print("Core modifications: 0; Model commits: 0")
    print("Persistent adoption / restart retention: NOT TESTED")
    print("[PASS] V3.7 CONTROLLED KNOWLEDGE RETENTION")


if __name__ == "__main__":
    main()
