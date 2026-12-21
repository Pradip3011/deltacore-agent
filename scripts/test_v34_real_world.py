"""V3.4.11: read-only GitHub pagination learning benchmark.

Real HTTP observations; controlled adapter schedule, not unrestricted autonomy.
Run from repository root. No credentials, retries, LLM calls or candidate fixtures.
"""
from __future__ import annotations
import copy
import hashlib
import json
import re
import secrets
import random
import sys
import tempfile
import time
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.parse import urlencode, urlparse, parse_qs

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.world_model.loop import PredictionErrorController, InMemoryTransitionStore
from app.world_model.experiment_planner import ExperimentProposal
from app.world_model.verifier import predict_with_model, verify_model_code
from app.world_model.semantic_normalizer import state_in_domain

DOMAIN = {"x": "finite_number"}
PER_PAGE = 100
MAX_REQUESTS = 32
MAX_BYTES = 8 * 1024 * 1024
TRAIN_REPO = "psf/requests"
HOLDOUT_REPOS = ("pypa/pip", "django/django", "pytest-dev/pytest")


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


def digest(code):
    return hashlib.sha256(code.encode("utf-8")).hexdigest()


class NoProvider:
    def __init__(self):
        self.calls = []
    def __getattr__(self, name):
        self.calls.append(name)
        raise AssertionError("Unexpected provider/guardrail access: " + name)


class GitHub:
    def __init__(self, directory):
        self.directory = directory
        self.count = 0
        self.remaining = None

    def get(self, repo, **params):
        if self.count >= MAX_REQUESTS or self.remaining == 0:
            raise RuntimeError("HTTP request/rate budget exhausted")
        if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo):
            raise ValueError("Invalid repository")
        url = "https://api.github.com/repos/" + repo + "/commits?" + urlencode(params)
        self.count += 1
        evidence = {"request": self.count, "url": url, "status": None}
        try:
            req = Request(url, headers={"Accept": "application/vnd.github+json",
                          "User-Agent": "DeltaCore-V34-Research-Benchmark",
                          "X-GitHub-Api-Version": "2022-11-28"})
            with urlopen(req, timeout=20) as response:
                evidence["status"] = response.status
                if urlparse(response.geturl()).hostname != "api.github.com":
                    raise RuntimeError("Unexpected response host")
                raw = response.read(MAX_BYTES + 1)
                if len(raw) > MAX_BYTES:
                    raise RuntimeError("Response exceeds byte budget")
                link = response.headers.get("Link", "")
                remaining = response.headers.get("X-RateLimit-Remaining")
                self.remaining = int(remaining) if remaining is not None else None
                evidence.update(link=link, remaining=self.remaining,
                                date=response.headers.get("Date"),
                                body_sha256=hashlib.sha256(raw).hexdigest())
                data = json.loads(raw)
                if type(data) is not list:
                    raise RuntimeError("Expected commit list")
                evidence["count"] = len(data)
                # Preserve minimal response evidence, not entire commit bodies.
                evidence["commit_shas"] = [item["sha"] for item in data]
                return data, link
        except Exception as exc:
            evidence["error"] = type(exc).__name__
            evidence["status"] = getattr(exc, "code", evidence["status"])
            raise
        finally:
            with (self.directory / "http_evidence.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(evidence, allow_nan=False) + "\n")

    @staticmethod
    def links(header):
        return {rel: url for url, rel in re.findall(r'<([^>]+)>\s*;\s*rel="([^"]+)"', header)}

    def setup(self, repo):
        data, _ = self.get(repo, per_page=1, page=1)
        sha = data[0]["sha"]
        if not re.fullmatch(r"[0-9a-f]{40}", sha):
            raise RuntimeError("Invalid pinned commit")
        _, header = self.get(repo, sha=sha, per_page=PER_PAGE, page=1)
        last = int(parse_qs(urlparse(self.links(header)["last"]).query)["page"][0])
        if last < 7:
            raise RuntimeError("Repository has insufficient pages")
        return {"repo": repo, "sha": sha, "last_page": last}

    def observe(self, context, x):
        # x is a pre-request feature, derived from pinned pagination metadata.
        offset = 2 * x
        if not float(offset).is_integer():
            raise ValueError("Unreachable page offset")
        page = context["last_page"] - int(offset)
        if page < 1:
            raise ValueError("Invalid page")
        data, header = self.get(context["repo"], sha=context["sha"],
                                per_page=PER_PAGE, page=page)
        # Label comes ONLY from the actual HTTP Link header.
        decision = "next" in self.links(header)
        return {"state": {"x": x}, "action": "CHECK",
                "next_state": {"x": .5, "decision": decision},
                "source": {**context, "page": page, "count": len(data),
                           "request": self.count}}


class Environment:
    def __init__(self, client, context):
        self.client, self.context = client, context
        self.state = {"x": -1}
        self.rows = []

    def get_state(self):
        return copy.deepcopy(self.state)

    def step(self, action):
        if action != "CHECK":
            raise ValueError("Unsupported action")
        row = self.client.observe(self.context, self.state["x"])
        row["state"] = self.get_state()
        self.rows.append(row)
        self.state = copy.deepcopy(row["next_state"])
        return self.get_state()

    def is_goal_reached(self):
        return False


def transition(row):
    return {k: copy.deepcopy(row[k]) for k in ("state", "action", "next_state")}


def score(code, rows):
    errors = []
    for i, row in enumerate(rows):
        try:
            predicted = predict_with_model(code, copy.deepcopy(row["state"]),
                                           row["action"], timeout_sec=3)
            if predicted != row["next_state"]:
                errors.append({"index": i, "predicted": predicted,
                               "expected": row["next_state"]})
        except Exception as exc:
            errors.append({"index": i, "error": type(exc).__name__})
    return {"correct": len(rows)-len(errors), "total": len(rows), "errors": errors}


def run(out, client):
    started = time.monotonic()
    context = client.setup(TRAIN_REPO)
    training_rows = [client.observe(context, x) for x in (0, 1, 3)]
    save(out/"training.json", training_rows)
    training = [transition(r) for r in training_rows]
    original = ('def predict_next_state(state, action):\n'
                '    return {"x": 0.5, "decision": state["x"] >= 1}\n\n'
                'def is_goal_reached(state):\n    return False\n')
    (out/"initial.py").write_text(original, encoding="utf-8")
    store = InMemoryTransitionStore()
    for row in training:
        store.log_transition(row["state"], row["action"], row["next_state"])
    env, provider = Environment(client, context), NoProvider()
    controller = PredictionErrorController(env=env, patcher=provider,
        guardrails=provider, models_dir=out/"models", transition_store=store,
        initial_model_code=original, llm_fallback_enabled=False,
        semantic_domain=DOMAIN)

    def propose(state):
        return [ExperimentProposal("check:" + str(state["x"]), state, "CHECK")]

    def authorize(p):
        return p.action == "CHECK" and p.state == env.get_state() and p.cost == 1

    def execute(p, *, timeout_sec):
        if timeout_sec <= 0 or not authorize(p):
            raise RuntimeError("Execution denied")
        return env.step(p.action)

    session = controller.run_active_learning(propose=propose, authorize=authorize,
        execute=execute, authorize_commit=lambda code, history: len(history)>len(training),
        max_hypotheses=4, max_steps=4, max_cost=4, max_seconds=90)
    save(out/"session.json", session)
    save(out/"active_observations.json", env.rows)
    history = store.get_all_transitions()
    save(out/"history.json", history)
    frozen = controller.model_path.read_text(encoding="utf-8")
    (out/"learned.py").write_text(frozen, encoding="utf-8")
    frozen_hash = digest(frozen)
    # Only now access holdout repositories. Randomize order, not the boundary strata.
    seed = secrets.randbits(64)
    rng = random.Random(seed)
    repos = list(HOLDOUT_REPOS)
    rng.shuffle(repos)
    holdout = []
    for repo in repos:
        ctx = client.setup(repo)
        offsets = [.5, 0, rng.choice([1, 1.5, 2, 2.5, 3]), rng.choice([-.5, -1, -1.5])]
        rng.shuffle(offsets)
        for x in offsets:
            holdout.append(client.observe(ctx, x))
        save(out/"holdout.json", {"seed": seed, "rows": holdout})
    baseline, learned = score(original, holdout), score(frozen, holdout)
    replay = verify_model_code(frozen, copy.deepcopy(history), timeout_sec=3)
    audit = [json.loads(line) for line in Path(session["audit_path"]).read_text(encoding="utf-8").splitlines()]
    def identity(row):
        s = row["source"]
        return (s["repo"], s["sha"], s["page"])
    train_ids = {identity(r) for r in training_rows + env.rows}
    holdout_ids = {identity(r) for r in holdout}
    checks = {
        "committed": session["committed"] is True and controller.model_version == 2,
        "model_changed": digest(original) != frozen_hash,
        "history_preserved": history[:len(training)] == training,
        "history_exact": replay.passed is True and not replay.timed_out and replay.passed_count == replay.total_count == len(history),
        "observations_logged": history == training + [transition(r) for r in env.rows] and bool(env.rows),
        "unique_survivor": len(session.get("surviving_hypotheses", [])) == 1,
        "baseline_discriminating": baseline["correct"] < len(holdout),
        "positive_improvement": learned["correct"] > baseline["correct"],
        "holdout_exact": learned["correct"] == len(holdout) == 12,
        "holdout_isolated": not (train_ids & holdout_ids) and len(holdout_ids) == 12 and all(r["source"]["repo"] != TRAIN_REPO for r in holdout),
        "frozen_model_unchanged": digest(controller.model_path.read_text(encoding="utf-8")) == frozen_hash,
        "budget_respected": len(env.rows) <= 4 and session.get("reserved_cost", 0) <= 4 and client.count <= MAX_REQUESTS,
        "zero_provider_access": not provider.calls,
        "domain_valid_evidence": all(state_in_domain(r[k], DOMAIN) for r in history + holdout for k in ("state", "next_state")),
        "commit_authorization_audited": any(r["event"] == "commit_authorized" and r["verified_transitions"] == len(history) for r in audit),
    }
    report = {"status": "PASS" if all(checks.values()) else "FAIL",
              "baseline": baseline, "learned": learned, "checks": checks,
              "session": session, "history_count": len(history),
              "initial_sha256": digest(original), "learned_sha256": frozen_hash,
              "http_requests": client.count, "provider_accesses": provider.calls,
              "elapsed_sec": time.monotonic()-started}
    return report


def main():
    workspace = ROOT/"workspace"
    workspace.mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="real-world-v34-", dir=workspace))
    client = GitHub(out)
    try:
        report = run(out, client)
    except Exception as exc:
        report = {"status": "INCOMPLETE", "error": type(exc).__name__,
                  "message": str(exc), "http_requests": client.count}
    report.update(candidate_fixtures_used=False, external_service="GitHub REST API",
                  controlled_adapter=True, fresh_process_replay_tested=False,
                  holdout_feature_values_may_overlap=True)
    save(out/"benchmark_report.json", report)
    if "baseline" in report:
        print("Baseline:", report["baseline"]["correct"], "/", report["baseline"]["total"])
        print("Learned:", report["learned"]["correct"], "/", report["learned"]["total"])
    for key, passed in report.get("checks", {}).items():
        print(("PASS" if passed else "FAIL") + ": " + key)
    if "error" in report:
        print(report["error"], report["message"])
    print("FINAL:", report["status"], "| report:", out/"benchmark_report.json")
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
