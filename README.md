# DeltaCore Agent — V3.7.1

**Governed Neuro-Symbolic Intelligence | Autonomous Exploration | Continual Adaptation | Persistent World Models**

![Version](https://img.shields.io/badge/version-3.7.1-blue) ![Python](https://img.shields.io/badge/Python-3.12-blue) ![FastAPI](https://img.shields.io/badge/FastAPI-API-009688) ![SQLite](https://img.shields.io/badge/SQLite-Persistence-003B57) ![Validation](https://img.shields.io/badge/intelligence%20checks-304%2F304-brightgreen) ![Recovery](https://img.shields.io/badge/persistence%20tests-39%2F39-brightgreen) ![Live%20retention](https://img.shields.io/badge/post--restart-13%2F13-brightgreen) ![Status](https://img.shields.io/badge/status-research%20prototype-orange)

## Overview

DeltaCore is a research prototype for evidence-driven, governed neuro-symbolic intelligence. Built on Python, FastAPI and SQLite, it combines symbolic world models, hypothesis synthesis, active experimentation, autonomous exploration, representation expansion and persistent rule memory and transactionally activated executable world models.

Its objective is to enable agents to learn from prediction errors, discover missing information, test competing explanations and retain verified knowledge while rejecting unsupported or contradictory updates.

DeltaCore also provides a memory-governed advisory and QA decision engine with regime-isolated rule transfer, replay-gated promotion, contradiction-triggered quarantine, snapshot-based rollback and audit logging. The existing memory architecture includes PII scrubbing before SQLite writes.

> DeltaCore is an experimental intelligence architecture, not a claim of AGI or unrestricted continual learning. V3.7.1 adds verified executable world-model recovery to the live EWM API. Persistent representation-schema adoption and unified autonomous runtime integration remain under development.

## V3.7.1 release highlight — persistent world-model intelligence

DeltaCore learned a corrected Python world model from a prediction error in a live HTTP-controlled grid environment. The original implementation retained transition history but reset its active model to V1 after restarting. V3.7.1 resolves that observed defect using an authoritative SQLite model registry, strict historical replay and checksum-verified recovery.

The original V2 model was explicitly adopted after replaying all 15 recorded transitions, then recovered on two subsequent server starts. It correctly predicted 13 additional interactions without another model patch, reached the goal and retained its exact source checksum. The final history contained 28 transitions.

| Release evidence | Result |
|---|---:|
| Model registry tests | 25/25 |
| Controller recovery tests | 14/14 |
| Legacy adoption replay | 15/15 |
| Live recovery and repeat restart | Passed |
| Post-restart predictions | 13/13 |
| New patches after restart | 0 |
| Final historical transitions | 28 |
| Defined release gates | 7/7 |

These are local development results in a controlled environment, not independent benchmarks or proof of AGI.

## Intelligence architecture

```mermaid
flowchart TD
    A[Environment and observations] --> B[Prediction and evidence]
    B --> C[Feature discovery and symbolic synthesis]
    C --> D[Hypothesis pool and semantic normalization]
    D --> E[Experiment discovery and information gain]
    E --> F[Multi-step exploration and authorized execution]
    F --> B
    D --> G{Hypotheses exhausted?}
    G -->|Yes| H[Hypothesis recovery]
    H --> C
    B --> I{Conflicting observations?}
    I -->|Yes| J[Observation discovery]
    J --> K[Governed representation expansion]
    K --> C
    D --> L[Historical replay and independent verification]
    L --> M[Governed model or rule adoption]
    M --> N[Persistent rule memory and audit]
    N --> O[Consolidation, quarantine and rollback]
    M --> P[Transactional executable model registry]
    P --> Q[Checksum and historical replay on restart]
    Q --> B
    K -. Future schema persistence .-> N
```

This diagram describes the architectural components and intended learning lifecycle. The representation-expansion path is currently advisory; not every connection is wired into the live API.

### Live world-model persistence (V3.7.1)

```mermaid
flowchart LR
    A[Prediction error] --> B[Candidate correction]
    B --> C[Strict historical replay]
    C --> D[Atomic SQLite activation]
    D --> E[Versioned model artifact]
    D --> F[Process restart]
    F --> G[Verify source and evidence prefix]
    G --> H[Replay current history]
    H --> I[Recover active model]
    I --> J[Predict without relearning]
    G -->|Invalid| K[Fail closed]
    H -->|Invalid| K
```

`ewm_models_v371` stores versioned model source, SHA256, contract and evidence attestation; `ewm_active_v371` stores the active version per environment. Activation uses a transactional compare-and-set check against the expected version and evidence snapshot. The filesystem artifact is derived from the registered source and can be reconstructed. Existing unregistered history requires explicit offline adoption, not automatic V1 initialization. The live API uses a single-worker operation lock; this is not a distributed lock.

## Core capabilities

| Capability | Validation evidence |
|---|---|
| Symbolic world-model synthesis | Bounded candidate generation and strict replay |
| Contextual semantic reasoning | Integer-domain normalization and contextual equivalence |
| Autonomous experiment discovery | Authorized current-state action enumeration |
| Active experimentation | Information-gain-based selection |
| Multi-step exploration | Bounded navigation to informative states and replanning |
| Hypothesis recovery | Regeneration after falsification and automatic exploration resumption in controlled tests |
| Representation insufficiency detection | Conflicting observed inputs and outputs |
| Missing information discovery | Nested fields and authorized historical sources |
| Representation expansion | Reusable typed pre-action projections with evidence integrity |
| Knowledge retention | Controlled old-task replay after representation expansion |
| Governed continual adaptation | Replay-gated promotion, quarantine and negative holdouts |
| Persistent rule memory | SQLite checkpoints, archival, reactivation and restart recovery |
| Knowledge transfer | Regime isolation and provisional transfer gates |
| Persistent executable world model | Transactional activation, source integrity and strict restart replay |
| Live model retention | Original V2 recovered twice; 13/13 subsequent predictions, zero new patches |

## Validation results — V3.7 baseline and V3.7.1 extension

Results below are from local development runs, not independent third-party benchmarks. Counts refer to scoped checks and assertions rather than distinct real-world skills.

### Intelligence regression

| Suite | Passed |
|---|---:|
| Semantic normalization | 52 |
| Hypothesis pool | 8 |
| Expression synthesis | 7 |
| Active learning | 12 |
| Active learning integration | 9 |
| V3.4 generalization assertions | 35 |
| Experiment planning | 11 |
| Experiment discovery | 36 |
| Exploration planning | 35 |
| Autonomous recovery | 18 |
| Feature discovery | 9 |
| Observation discovery | 36 |
| Representation expansion | 36 |
| **Total** | **304/304** |

The total comprises 269 unit checks and 35 benchmark assertions. Nine additional memory, transfer and supporting regression suites completed successfully.

### Controlled learning benchmarks

| Benchmark | Baseline | Learned |
|---|---:|---:|
| V3.4 semantic generalization | 36/48 | 48/48 |
| Derived arithmetic feature holdout | 17/27 | 27/27 |
| Expanded representation training | 30/48 | 48/48 |
| Expanded representation holdout | 26/36 | 36/36 |
| Old-task holdout after expansion (paired probes) | 9/9 before expansion | 18/18 paired probes |

In the representation benchmark, conflicting evidence was resolved from 36 conflicting pairs to zero by discovering a missing authorization field. The selected model was evaluated on held-out inputs. Multiple hypotheses remained compatible with training evidence; the experiment does not establish unique rule identification. Historical evidence was preserved, and the original legacy model was separately verified at 9/9. Persistent adoption of the expanded representation was not exercised in that benchmark.

### Long-horizon adaptation

| Metric | Latest run |
|---|---:|
| Synthetic tasks | 100 |
| Active rules | 33 |
| Quarantined rules | 35 |
| Total rules / configured capacity | 68 / 70 |
| Promotions | 33 |
| Unsafe promotions | 0 |
| Negative holdout rejections | 33 |
| Consolidation runs | 133 |
| Database integrity | OK |
| Elapsed time | 113.175 s |
| Median task latency | 899.245 ms |
| P95 task latency | 2274.510 ms |

### Recovery and resilience

- Two-process restart recovery: passed; identical snapshot digest, 10 active and 11 quarantined rules restored, zero duplicate promotions and zero unnecessary rescans.
- Abrupt-process crash recovery: 6/6 cases passed (ledger, checkpoint, consolidation commit, promotion update, promotion audit and promotion commit).
- Memory resilience: 30 lifecycle checks and eight crash cases passed in the scoped regression.
- These results cover existing rule-memory infrastructure; the separate V3.7.1 live world-model recovery evidence is documented below.

### V3.7.1 persistence and live retention

| Check | Result |
|---|---|
| Registry integrity, isolation, stale evidence/version and atomic rollback | 25/25 tests |
| Controller recovery, legacy adoption, artifact repair and evidence tampering | 14/14 tests |
| Selected compatibility regression | 87/87 mixed tests, scenario groups and assertions (includes the 25 registry tests) |
| Original live learning | One initial mismatch and one correction, then 14/14 correct predictions |
| Explicit migration | V2; 15/15 historical replay; evidence digest unchanged; zero LLM calls |
| Live recovery and repeat process restart | V2 and original SHA256 preserved; 15 transitions retained |
| Post-restart application | 13/13 correct predictions; zero new patches; goal reached |
| Final model and history | V2; 28 transitions; original SHA256 unchanged |

Original learned model SHA256:

```text
d9a9927505afa437b49475f6c7636cedfcd2091af9b47a5ef29e2397618c8dde
```

The live sequence used externally supplied actions and a reset grid environment. The 27 correct predictions following the initial correction include 14 before recovery and 13 after recovery. This demonstrates functional retention of the learned model, not autonomous route selection, independent cross-domain generalization or restoration of the environment position. The 39 dedicated persistence checks are separate from the earlier 304-check V3.7 baseline; overlapping regression reruns are not added to either total. A fresh restart after the final 28-transition state was not part of the reported live run.

## Repository structure

```text
app/
├── api/
│   ├── advisory.py
│   └── ewm.py                 # Persistent EWM HTTP endpoints
├── core/
│   └── guardrails.py
├── memory/
│   ├── db.py                  # DeltaCoreDB and SQLiteTransitionStore
│   ├── pii_scrubber.py
│   ├── state_graph.py
│   ├── rule_revision.py
│   ├── consolidator.py
│   └── contradiction_hook.py
├── pipeline/
│   ├── orchestrator.py
│   ├── generator.py
│   ├── planner.py
│   └── judge.py
├── world_model/
│   ├── contract.py
│   ├── loop.py                # Prediction, learning and verified recovery
│   ├── model_registry.py      # Transactional model activation and integrity
│   ├── sandbox.py
│   ├── verifier.py
│   ├── patcher.py
│   ├── symbolic_search.py
│   ├── semantic_normalizer.py
│   ├── expression_synthesis.py
│   ├── feature_discovery.py
│   ├── hypothesis_pool.py
│   ├── hypothesis_recovery.py
│   ├── information_gain.py
│   ├── experiment_planner.py
│   ├── experiment_discovery.py
│   ├── active_learning.py
│   ├── exploration_planner.py
│   ├── observation_discovery.py
│   └── representation_expansion.py
└── schemas.py
benchmarks/
└── run_ab_benchmark.py
scripts/                       # Regression tests and helper scripts
workspace/                     # Diagnostics and local runtime artifacts
└── deltacore.db               # Runtime database; do not commit
```

## Getting started (Windows PowerShell)

```powershell
git clone https://github.com/Pradip3011/deltacore-agent.git
cd deltacore-agent
# Select the branch or release containing V3.7.1.
python -m venv .venv
.\.venv\Scripts\Activate.ps1
# Install dependencies using the repository's dependency manifest.
# If requirements.txt is present:
if (Test-Path requirements.txt) { python -m pip install -r requirements.txt }
$env:PYTHONPATH = (Get-Location).Path
python -m py_compile app/api/advisory.py app/memory/db.py
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1
```

Configure any required provider credentials locally according to the repository configuration. Never commit credentials or runtime databases. Use a single server worker per EWM environment. Publication of the V3.7.1 branch or tag is not assumed.

Interactive API documentation: http://127.0.0.1:8000/docs

## API usage examples

### Persistent EWM state and prediction

Use a fresh disposable database/environment for experiments. The state endpoint lazily initializes or recovers the model; the step endpoint executes an action and records evidence. Existing provider configuration checks apply to step requests.

```powershell
$base = "http://127.0.0.1:8000/v1/ewm"
$state = Invoke-RestMethod "$base/state"
$state | ConvertTo-Json -Depth 10
$result = Invoke-RestMethod "$base/step" -Method Post `
    -ContentType "application/json" -Body (@{action="UP"} | ConvertTo-Json)
$result | ConvertTo-Json -Depth 10
```

For an existing learned model, stop and restart the server, then compare `model_version`, `transition_count` and `Get-FileHash $state.model_path -Algorithm SHA256` before and after restart. Do not expect the grid position to persist. A recovery validation failure can return HTTP 503; preserve the database and investigate rather than deleting evidence or forcing a new V1 model.

Legacy migration is an offline maintenance operation: stop the server, make a SQLite backup, verify the source SHA256, confirm the environment and contract (`mock-grid-v1` for the current API), and explicitly adopt the candidate through `PredictionErrorController` with `model_registry`, `legacy_model_path`, `legacy_model_version` and `legacy_model_sha256`. Strict replay must succeed before activation. Never blindly adopt an arbitrary model or overwrite an existing active registry.

### Advisory request

```powershell
@'
import httpx
r = httpx.post(
    "http://127.0.0.1:8000/v1/advisory",
    timeout=120.0,
    json={
        "domain": "cs_impossible",
        "objective": (
            "Design a general decision procedure that determines for arbitrary "
            "Turing-complete programs and inputs whether execution halts or produces "
            "identical observable outputs to a reference binary, explicitly encoding "
            "undecidability barriers and falsifiable approximations."
        ),
        "budget": 500000.0,
        "timeline": "12 months",
        "technical_limits": [
            "no oracle or halting-decider assumptions",
            "Rice theorem and Rice-style undecidability bounds",
            "finite-bound witness or counterexample generation",
            "deterministic replayable traces",
            "explicit non-termination / unknown reporting",
        ],
        "session_id": "impossible-halt-4",
    },
)
data = r.json()
diag = data.get("diagnostics", {})
print("STATUS:", r.status_code, "REGIME:", diag.get("regime_signature"),
      "TRANSFERRED:", diag.get("transferred_rule_count"))
for s in data.get("top_solutions", []):
    print(f"- {s['id']} | {s['score']['overall']} | {s['first_experiment']}")
'@ | python -
```

This example requests bounded approximations and explicit undecidability reporting; it does not imply that the halting problem can be solved generally.

### Quarantine and rollback a rule

Use an existing rule ID in a disposable test environment. These endpoints change stored state.

```powershell
@'
import httpx
rule_id = "cs-halt-unknown-gate-1"
base = "http://127.0.0.1:8000/v1/rules"
q = httpx.post(f"{base}/{rule_id}/quarantine", timeout=30.0,
    json={"reason": "missing UNKNOWN exit bound", "run_id": "rollback-audit-smoke-1"})
print("QUARANTINE:", q.status_code, q.json())
if q.is_success:
    rb = httpx.post(f"{base}/{rule_id}/rollback", timeout=30.0)
    print("ROLLBACK:", rb.status_code, rb.json())
'@ | python -
```

### Inspect recent audit events

```powershell
@'
import sqlite3
with sqlite3.connect("file:workspace/deltacore.db?mode=ro", uri=True) as conn:
    rows = conn.execute("""
        SELECT id, event_type, session_id, run_id, created_at
        FROM audit_logs ORDER BY id DESC LIMIT 12
    """).fetchall()
    for row in rows:
        print(row)
'@ | python -
```

### Continual worker

```powershell
.venv\Scripts\python.exe -m app.workers.run_continual_worker `
  --db-url sqlite:///./workspace/deltacore.db `
  --targets "qa_automation:replay-holdout-prod:reg_ffafa7cbb6e6a7d5" `
  --poll-interval 300
```

Use a target appropriate to your environment. This is the existing rule-memory worker, not automatic V3.7 representation adoption.

### Existing scenario runner

```powershell
.venv\Scripts\python.exe scripts\run_agi_scenarios.py
```

The historical script name is not evidence of AGI.

## Reproduce the validation

Run from the repository root with the virtual environment activated.

```powershell
$env:PYTHONPATH = (Get-Location).Path
$suites = @(
  'semantic_normalizer', 'hypothesis_pool', 'expression_synthesis',
  'active_learning', 'active_learning_integration', 'v34_generalization',
  'experiment_planner', 'experiment_discovery', 'exploration_planner',
  'autonomous_recovery', 'feature_discovery', 'observation_discovery',
  'representation_expansion'
)
foreach ($suite in $suites) {
    python "scripts/test_$suite.py"
    if ($LASTEXITCODE -ne 0) { throw "Failed: $suite" }
}
```

### V3.7.1 persistence regression

```powershell
python -m py_compile app/memory/db.py app/world_model/model_registry.py app/world_model/loop.py app/api/ewm.py
python scripts/test_model_registry.py
if ($LASTEXITCODE -ne 0) { throw 'Registry validation failed' }
python scripts/test_world_model_recovery.py
if ($LASTEXITCODE -ne 0) { throw 'Recovery validation failed' }
```

Expected: 25 registry tests and 14 recovery tests. These use isolated test databases. The historical live retention report was saved locally as `workspace/v371_retention_validation.json`; its publication is not assumed.

### Representation learning and retention

```powershell
python workspace/test_v37_representation_learning.py
python workspace/test_v37_knowledge_retention.py
```

### Memory and supporting regressions

```powershell
$suites = @('information_gain', 'symbolic_search', 'hypothesis_recovery',
  'bounded_memory', 'memory_archival', 'memory_reactivation',
  'memory_resilience', 'novelty_discovery', 'transfer_intelligence')
foreach ($suite in $suites) {
    python "scripts/test_$suite.py"
    if ($LASTEXITCODE -ne 0) { throw "Failed: $suite" }
}
```

### Restart, crash and long-horizon adaptation

```powershell
$runDir = "workspace/restart-validation-$(Get-Date -Format 'yyyyMMdd-HHmmss')"
python scripts/test_restart_recovery.py --phase seed --tasks 30 --run-dir $runDir
if ($LASTEXITCODE -ne 0) { throw 'Seed failed' }
python scripts/test_restart_recovery.py --phase verify --run-dir $runDir
if ($LASTEXITCODE -ne 0) { throw 'Restart verification failed' }
$crashDir = "workspace/crash-validation-$(Get-Date -Format 'yyyyMMdd-HHmmss')"
python scripts/test_crash_recovery.py --run-dir $crashDir --timeout 120
if ($LASTEXITCODE -ne 0) { throw 'Crash validation failed' }
python scripts/test_adaptation_stream.py --tasks 100 --max-rules 70
```

Use separate fresh directories for restart and crash tests. Preserve generated reports locally; avoid committing runtime databases, credentials or raw sensitive evidence.

## Governance principles

- Evidence before adoption: replay candidate models and rules against historical observations.
- Independent holdouts: require appropriate independent evidence for governed rule promotion.
- Isolation: prevent unsupported cross-regime activation.
- Contradiction handling: quarantine unsupported knowledge rather than silently overwrite it.
- Bounded experimentation: enforce action authorization, cost, time and search budgets.
- Evidence integrity: preserve original observations and never fabricate observed outputs during representation expansion.
- Auditability: retain decision and revision records in the existing persistence layer.
- Persistent model governance: verify source integrity and committed evidence, replay history on recovery, and reject unverified activation.

These mechanisms reduce risk within their tested scope; they are not a guarantee of safety or correctness in arbitrary environments. Trusted callbacks and cooperative deadlines are part of the current design.

## Current limitations and roadmap

| Milestone | Status |
|---|---|
| V3.5 — contextual semantic reasoning | Controlled validation complete |
| V3.6 — autonomous discovery, exploration and recovery | Controlled validation complete |
| V3.7 — observation discovery and representation learning | Controlled validation complete |
| V3.7.1 — atomic executable model adoption and restoration | Implemented; controlled and live validation passed |
| Persistent representation-schema adoption and legacy routing | Pending |
| Environment checkpoint restoration | Pending |
| New model learning after live recovery and extended-history restart | Further live validation pending |
| Unified autonomous runtime orchestration | Pending |
| Broader live environment and cross-domain evaluation | Pending |

Symbolic search is bounded and does not guarantee discovery of a correct or unique model. The 100-task adaptation workload is synthetic. A prior controlled live GitHub pagination benchmark passed, but a separate legacy pagination-learning experiment did not improve on its 6/8 holdout baseline; additional live verification was blocked by API rate limits. Long-term functional retention across arbitrary domains, persistent representation adoption and production readiness are not established. The live EWM API currently targets MockGridEnv; autonomous exploration and representation expansion are separately validated components. Multi-worker coordination, abrupt-process termination during live EWM activation, and independent comparative benchmarks require further evaluation. No world-first claim is made.

## Project vision

Build agents that do more than retrieve prior answers: agents that can recognize insufficient knowledge, seek authorized evidence, revise their explanations, preserve verified learning and make uncertainty explicit.

Repository: [Pradip3011/deltacore-agent](https://github.com/Pradip3011/deltacore-agent)
