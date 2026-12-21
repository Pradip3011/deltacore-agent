"""V3.4.10 semantic-domain generalization benchmark; no network or candidate fixtures.
Run from repo root. Reports are retained even when learning fails.
Two related threshold regimes, not a claim of domain-general intelligence.
"""
from __future__ import annotations
import asyncio
import copy
import hashlib
import json
import random
import secrets
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.world_model.loop import PredictionErrorController, InMemoryTransitionStore
from app.world_model.experiment_planner import ExperimentProposal
from app.world_model.verifier import predict_with_model, verify_model_code
from app.world_model.semantic_normalizer import state_in_domain


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')


def digest(code):
    return hashlib.sha256(code.encode('utf-8')).hexdigest()


class NoProvider:
    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        self.calls.append(name)
        raise AssertionError('Unexpected provider or guardrail access: ' + name)


class ThresholdEnvironment:
    def __init__(self, sign, start):
        self.sign = sign
        self.state = {'x': start}
        self.calls = []

    def get_state(self):
        return copy.deepcopy(self.state)

    def step(self, action):
        if action != 'CHECK':
            raise ValueError('Unsupported action')
        self.calls.append(action)
        self.state = {'x': self.sign * .5, 'decision': self.sign * self.state['x'] > 0}
        return self.get_state()

    def is_goal_reached(self):
        return False


def observe(sign, x):
    env = ThresholdEnvironment(sign, x)
    return {'state': env.get_state(), 'action': 'CHECK', 'next_state': env.step('CHECK')}


def score(code, rows):
    errors = []
    correct = 0
    for i, row in enumerate(rows):
        try:
            predicted = predict_with_model(code, copy.deepcopy(row['state']), row['action'], timeout_sec=3)
            if predicted == row['next_state']:
                correct += 1
            else:
                errors.append({'index': i, 'predicted': predicted, 'expected': row['next_state']})
        except Exception as exc:
            errors.append({'index': i, 'error': type(exc).__name__})
    return {'correct': correct, 'total': len(rows), 'accuracy': correct / len(rows), 'errors': errors}


def run_case(directory, sign):
    directory.mkdir()
    start = time.monotonic()
    training = [observe(sign, sign*x) for x in (0, 1, 3)]
    save(directory/'training.json', training)
    original = ('def predict_next_state(state, action):\n'
                f'    return {{"x": {sign*.5!r}, "decision": state["x"] {">=" if sign == 1 else "<="} {sign}}}\n\n'
                'def is_goal_reached(state):\n    return False\n')
    (directory/'initial.py').write_text(original, encoding='utf-8')
    store = InMemoryTransitionStore()
    for row in training:
        store.log_transition(row['state'], row['action'], row['next_state'])
    env = ThresholdEnvironment(sign, -sign)
    provider = NoProvider()
    controller = PredictionErrorController(env=env, patcher=provider, guardrails=provider,
        models_dir=directory/'models', transition_store=store, initial_model_code=original,
        llm_fallback_enabled=False, semantic_domain={"x": "finite_number"})

    def propose(state):
        return [ExperimentProposal('check:' + str(state['x']), state, 'CHECK')]

    def authorize(p):
        return p.action == 'CHECK' and p.state == env.get_state() and p.cost == 1

    def execute(p, *, timeout_sec):
        if timeout_sec <= 0 or not authorize(p):
            raise RuntimeError('Execution denied')
        return env.step(p.action)

    # No oracle or holdout in the commit policy. Controller independently replays.
    session = controller.run_active_learning(propose=propose, authorize=authorize,
        execute=execute, authorize_commit=lambda code, history: len(history) > len(training),
        max_hypotheses=4, max_steps=4, max_cost=4, max_seconds=60)
    save(directory/'session.json', session)
    history = store.get_all_transitions()
    save(directory/'history.json', history)
    frozen = controller.model_path.read_text(encoding='utf-8')
    (directory/'learned.py').write_text(frozen, encoding='utf-8')
    frozen_hash = digest(frozen)
    # Draw holdout only AFTER model freeze. Balanced, unique, unseen scalar inputs.
    seed = secrets.randbits(64)
    rng = random.Random(seed)
    used = {r['state']['x'] for r in history}
    values = []
    for lo, hi in ((-20,-1),(-.99,-.01),(.01,.99),(1,20)):
        group = []
        while len(group) < 6:
            x = round(rng.uniform(lo,hi), 6)
            if x not in used:
                used.add(x)
                group.append(x)
        values.extend(group)
    rng.shuffle(values)
    holdout = [observe(sign, x) for x in values]
    save(directory/'holdout.json', {'seed': seed, 'rows': holdout})
    baseline = score(original, holdout)
    learned = score(frozen, holdout)
    replay = verify_model_code(frozen, copy.deepcopy(history), timeout_sec=3)
    audit = [json.loads(line) for line in Path(session['audit_path']).read_text(encoding='utf-8').splitlines()]
    initial = next((r for r in audit if r['event'] == 'initial_pool'), {})
    synthesis = next((r for r in audit if r['event'] == 'synthesis'), {})
    duplicate_records = synthesis.get('semantic_duplicates', []) + initial.get('semantic_duplicates', [])
    # Deliberately invalid live state, only after frozen-model evaluation.
    # This is a guard probe, not learning evidence or a holdout observation.
    before_state = env.get_state()
    before_calls = list(env.calls)
    before_history = store.get_all_transitions()
    before_version = controller.model_version
    domain_blocked = False
    try:
        env.state = {'x': True}
        try:
            asyncio.run(controller.step_and_learn('CHECK'))
        except ValueError as exc:
            domain_blocked = 'outside semantic domain' in str(exc)
    finally:
        env.state = before_state
    domain_guard = (domain_blocked and env.calls == before_calls
                    and store.get_all_transitions() == before_history
                    and controller.model_version == before_version
                    and digest(controller.model_path.read_text(encoding='utf-8')) == frozen_hash)
    commit_events = [r for r in audit if r['event'] == 'commit_authorized']
    checks = {
        'committed': session['committed'] is True and controller.model_version == 2,
        'model_changed': digest(original) != frozen_hash,
        'history_preserved': history[:len(training)] == training,
        'history_exact': replay.passed is True and not replay.timed_out and replay.passed_count == replay.total_count == len(history),
        'observations_logged': len(history) == len(training) + len(env.calls) and len(env.calls) > 0,
        'unique_survivor': len(session.get('surviving_hypotheses', [])) == 1,
        'baseline_discriminating': baseline['correct'] < len(holdout),
        'positive_improvement': learned['correct'] > baseline['correct'],
        'holdout_exact': learned['correct'] == len(holdout),
        'holdout_isolated': not ({r['state']['x'] for r in history} & set(values)),
        'frozen_model_unchanged': digest(controller.model_path.read_text(encoding='utf-8')) == frozen_hash,
        'budget_respected': len(env.calls) <= 4 and session.get('reserved_cost', 0) <= 4,
        'zero_provider_access': not provider.calls,
        'semantic_domain_enabled': session.get('semantic_domain') == {'x': 'finite_number'},
        'domain_violation_blocked': domain_guard,
        'domain_valid_evidence': all(state_in_domain(r[k], {'x': 'finite_number'})
                                     for r in history + holdout for k in ('state', 'next_state')),
        'commit_authorization_audited': len(commit_events) == 1 and commit_events[0].get('verified_transitions') == len(history),
    }
    if sign == 1:
        checks['semantic_duplicate_handling'] = bool(duplicate_records)
    report = {'status': 'PASS' if all(checks.values()) else 'FAIL', 'sign': sign,
        'seed': seed, 'baseline': baseline, 'learned': learned, 'checks': checks,
        'initial_pool': initial, 'semantic_duplicate_records': duplicate_records,
        'semantic_duplicate_gate_applicable': sign == 1, 'domain_guard_probe': domain_guard, 'session': session, 'history_count': len(history),
        'provider_accesses': provider.calls, 'initial_sha256': digest(original),
        'learned_sha256': frozen_hash, 'elapsed_sec': time.monotonic()-start}
    save(directory/'benchmark_report.json', report)
    print(f"{directory.name}: {report['status']} | baseline={baseline['correct']}/{len(holdout)} | learned={learned['correct']}/{len(holdout)} | reason={session['reason']}", flush=True)
    for key, passed in checks.items():
        print(f"  {'PASS' if passed else 'FAIL'}: {key}")
    return report


def main():
    workspace = ROOT/'workspace'
    workspace.mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix='generalization-v34-semantic-', dir=workspace))
    results = {}
    for name, sign in (('positive_threshold', 1), ('negative_threshold', -1)):
        try:
            results[name] = run_case(out/name, sign)
        except Exception as exc:
            results[name] = {'status': 'ERROR', 'error': type(exc).__name__, 'message': str(exc)}
            print(name, results[name], flush=True)
    passed = all(r['status'] == 'PASS' for r in results.values())
    save(out/'benchmark_report.json', {'status': 'PASS' if passed else 'FAIL_OR_INCOMPLETE',
        'benchmark_revision': '3.4.10', 'controlled_simulation': True, 'fresh_process_replay_tested': False,
        'real_world_tested': False, 'candidate_fixtures_used': False, 'cases': results})
    print('FINAL:', 'PASS' if passed else 'FAIL_OR_INCOMPLETE', '| report:', out/'benchmark_report.json')
    return 0 if passed else 1


if __name__ == '__main__':
    sys.exit(main())
