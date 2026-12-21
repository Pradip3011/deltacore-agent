"""V3.3 symbolic adaptation benchmark. Default: preflight; --symbolic: offline learning.
No provider is instantiated in either mode.
Controlled simulation; no autonomous exploration or automatic restart claim.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import random
import secrets
import time
import subprocess
import sys
import tempfile
from pathlib import Path

from test_live_world_model_learning import (
    ROOT, NovelGrid, collect, score, digest,
    Settings, GuardrailEngine, DeltaCoreDB, SQLiteTransitionStore,
    PredictionErrorController, ModelPatcher, verify_model_code,
)

EXPECTED_HASH = "5d2a8ead6ae7ed1182bb88d86dd6d61ce33a67e971e54ac03a3fcdaf6da54172"
DEFAULT_SOURCE = ROOT / "workspace" / "live-world-v32-fj0cibbm"
ACTIONS = ["UP", "DOWN", "LEFT", "RIGHT"]
OLD_ACTIONS = ["RIGHT","RIGHT","UP","DOWN","LEFT","LEFT","DOWN","DOWN","RIGHT","UP"]
NEW_ACTIONS = ["UP","UP","UP","RIGHT","LEFT","DOWN","DOWN","RIGHT","LEFT","UP"]
DELTAS = {"UP":(1,0), "DOWN":(-1,0), "LEFT":(0,-1), "RIGHT":(0,1)}


def save(path, value):
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def key(row):
    return json.dumps([row["state"], row["action"]], sort_keys=True)


def training_env():
    return NovelGrid(width=8, height=6, start=(5,5),
                     goal=(7,5), walls=[(4,4),(6,4)])


def fresh_holdout(training, seed):
    """96 cases, balanced across actions, aspect ratios and outcome categories."""
    rng = random.Random(seed)
    seen = {key(row) for row in training}
    rows = []
    for action in ACTIONS:
        dx, dy = DELTAS[action]
        for wide in (True, False):
            for category in ("boundary", "wall", "free", "extended_axis"):
                count = 0
                for _ in range(2000):
                    short = rng.randint(9, 12)
                    long = short + rng.randint(3, 6)
                    w, h = (long, short) if wide else (short, long)
                    x, y = rng.randrange(w), rng.randrange(h)
                    if category == "boundary":
                        if dx: x = w-1 if dx > 0 else 0
                        if dy: y = h-1 if dy > 0 else 0
                    if category == "extended_axis":
                        if wide: x = rng.randrange(h+1, w)
                        else: y = rng.randrange(w+1, h)
                    nx, ny = x+dx, y+dy
                    inside = 0 <= nx < w and 0 <= ny < h
                    if category != "boundary" and not inside:
                        continue
                    if category == "extended_axis" and not (nx >= h if wide else ny >= w):
                        continue
                    goal = (w-1, h-1)
                    if (x,y) == goal or (category == "wall" and (nx,ny) == goal):
                        continue
                    walls = {(rng.randrange(w),rng.randrange(h)) for _ in range(4)}
                    walls -= {(x,y),goal,(nx,ny)}
                    if category == "wall": walls.add((nx,ny))
                    row = collect(NovelGrid(width=w,height=h,start=(x,y),
                                  goal=goal,walls=sorted(walls)), [action])[0]
                    if key(row) in seen: continue
                    seen.add(key(row))
                    rows.append(row)
                    count += 1
                    if count == 3: break
                require(count == 3, "Could not construct balanced holdout")
    rng.shuffle(rows)
    require(len(rows) == 96, "Unexpected holdout count")
    return rows


class ForbiddenRouter:
    """Any provider invocation is a benchmark failure, even if caught upstream."""
    def __init__(self):
        self.calls = []

    async def complete(self, request):
        self.calls.append({"role": request.role, "status": "blocked"})
        raise RuntimeError("Provider invocation forbidden in symbolic benchmark")


def exact(code, rows):
    result = verify_model_code(code, rows)
    return (result.passed and not result.timed_out
            and result.passed_count == result.total_count == len(rows))


async def main(args):
    source = Path(args.source).resolve()
    model = source / "models" / "world_model_v4.py"
    evidence = source / "training.json"
    require(model.is_file() and evidence.is_file(), "Original model/training evidence missing")
    original_hash = digest(model)
    evidence_hash = digest(evidence)
    require(original_hash == EXPECTED_HASH, "Original V4 SHA-256 differs from recorded experiment")
    require(evidence_hash == "3730f1bdffbfd7eec456dc465073c24c6ea5d6679ab9c51697502adb73cf9472", "Original evidence hash mismatch")
    code = model.read_text(encoding="utf-8")
    old = json.loads(evidence.read_text(encoding="utf-8"))
    require(old == collect(NovelGrid(), OLD_ACTIONS),
            "Original training evidence differs from reproduced environment outcomes")
    require(exact(code, old), "Original model no longer passes historical replay")
    workspace = ROOT / "workspace"
    workspace.mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="adaptive-generalization-v33-", dir=workspace))
    print("REPORT DIRECTORY:", out, flush=True)
    new_expected = collect(training_env(), NEW_ACTIONS)
    holdout = fresh_holdout(old + new_expected, args.seed)
    save(out / "original_training.json", old)
    save(out / "holdout.json", holdout)
    baseline = score(code, holdout)
    report = {"status":"PREFLIGHT_PASS", "source_model_sha256":original_hash,
              "source_training_sha256":evidence_hash, "seed":args.seed,
              "baseline":baseline, "old_training_count":len(old),
              "new_training_count":len(new_expected), "symbolic_requested":args.symbolic,
              "provider_call_cap":0, "provider_retries":0,
              "benchmark_only_changes_engine":False, "automatic_restart_recovery_tested":False,
              "autonomous_action_selection_tested":False, "external_real_world_tested":False,
              "actual_monetary_cost_verified":False}
    print(f"Original historical replay: {len(old)}/{len(old)}", flush=True)
    print(f"Frozen V4 fresh holdout: {baseline['correct']}/{len(holdout)}", flush=True)
    print("Rectangular training cases:", len(new_expected), flush=True)
    save(out / "benchmark_report.json", report)
    if not args.symbolic:
        print("PREFLIGHT: PASS (no API calls)", flush=True)
        return 0

    started = time.monotonic()
    router = None
    db = None
    try:
        settings = Settings(llm_provider="mock")
        router = ForbiddenRouter()
        report["calls"] = router.calls
        db = DeltaCoreDB("sqlite:///" + (out / "experience.db").resolve().as_posix())
        store = SQLiteTransitionStore(db, env_id="adaptive-generalization")
        for row in old:
            store.log_transition(row["state"], row["action"], row["next_state"])
        require(store.get_all_transitions() == old, "Historical evidence copy mismatch")
        guard = GuardrailEngine(max_run_cost_usd=settings.max_run_cost_usd,
                                daily_cost_cap_usd=settings.daily_cost_cap_usd)
        controller = PredictionErrorController(
            env=training_env(), patcher=ModelPatcher(router), guardrails=guard,
            models_dir=out / "models", transition_store=store,
            initial_model_code=code, run_id="adaptive-generalization",
            max_patch_retries=3, mdl_refactor_interval=0,
            symbolic_enabled=True, symbolic_max_candidates=32,
            symbolic_max_seconds=20.0, llm_fallback_enabled=False)
        require(controller.model_code == code, "Controller did not initialize from saved model")
        report["steps"] = []
        for action in NEW_ACTIONS:
            result = await controller.step_and_learn(action)
            report["steps"].append({"action":action, "patched":result.patched,
                "matched":result.prediction_matched, "version":result.model_version,
                "patch_attempts":result.patch_attempts, "diagnostics":result.diagnostics})
            print(f"  {action}: patched={result.patched}, version={result.model_version}", flush=True)
        history = store.get_all_transitions()
        save(out / "training.json", history)
        require(history == old + new_expected, "Training evidence mismatch")
        learned = controller.model_code
        final = score(learned, holdout)
        historical = score(learned, history)
        # Explicit reload in fresh process; no automatic engine recovery claim.
        final_path = controller.model_path
        final_hash = digest(final_path)
        child = subprocess.run([sys.executable, str(Path(__file__).resolve()),
                               "--retention-child", str(final_path), str(out / "holdout.json")],
                               capture_output=True, text=True, check=True, timeout=240, cwd=ROOT)
        restored = json.loads(child.stdout)
        # Check all four action mappings on independent unobstructed interior states.
        movement = collect(NovelGrid(width=11,height=12,start=(5,5),
                                     goal=(10,11),walls=[]), ACTIONS)
        movement_result = score(learned, movement)
        checks = {
            "original_history_preserved": exact(learned, old),
            "all_history_exact": historical["correct"] == len(history) and exact(learned, history),
            "holdout_exact": final["correct"] == len(holdout) and exact(learned, holdout),
            "baseline_discriminating": baseline["correct"] <= len(holdout)-24,
            "positive_improvement": final["correct"] > baseline["correct"],
            "movement_preserved": movement_result["correct"] == 4,
            "patch_committed": controller.model_version > 1 and final_hash != original_hash,
            "zero_provider_calls": not router.calls,
            "symbolic_correction": any(step["patched"] for step in report["steps"]) and all(
                step["diagnostics"].get("correction_source") == "symbolic"
                for step in report["steps"] if step["patched"]),
            "retention": restored["flags"] == final["flags"] and digest(final_path) == final_hash,
            "source_unchanged": digest(model) == original_hash and digest(evidence) == evidence_hash,
        }
        report.update(learned=final, historical=historical, movement=movement_result,
                      retention=restored, checks=checks, model_path=str(final_path),
                      model_sha256=final_hash, model_version=controller.model_version,
                      status="PASS" if all(checks.values()) else "FAIL")
        print(f"Fresh holdout: {baseline['correct']}/{len(holdout)} -> {final['correct']}/{len(holdout)}", flush=True)
        print(f"Historical: {historical['correct']}/{len(history)}", flush=True)
        for name, passed in checks.items():
            print(f"  {name}: {'PASS' if passed else 'FAIL'}", flush=True)
    except Exception as exc:
        report.update(status="ERROR", error_type=type(exc).__name__)
        # Avoid exposing API credentials or request payloads.
        print("ERROR:", type(exc).__name__, flush=True)
    finally:
        if db is not None:
            db.close()
        report["elapsed_sec"] = time.monotonic() - started
        report["source_unchanged"] = digest(model) == original_hash and digest(evidence) == evidence_hash
        save(out / "benchmark_report.json", report)
    print("FINAL:", report["status"], flush=True)
    print("REPORT:", out / "benchmark_report.json", flush=True)
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=str(DEFAULT_SOURCE))
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--symbolic", action="store_true")
    parser.add_argument("--retention-child", nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.retention_child:
        model, evidence = map(Path, args.retention_child)
        print(json.dumps(score(model.read_text(encoding="utf-8"),
                               json.loads(evidence.read_text(encoding="utf-8")))))
    else:
        if args.seed is None: args.seed = secrets.randbits(64)
        raise SystemExit(asyncio.run(main(args)))
