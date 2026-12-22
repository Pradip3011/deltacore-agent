# DeltaCore Agent — V3.7

**Governed Neuro-Symbolic Intelligence | Autonomous Exploration | Continual Adaptation**

![Version](https://img.shields.io/badge/version-3.7-blue) ![Python](https://img.shields.io/badge/Python-3.12-blue) ![FastAPI](https://img.shields.io/badge/FastAPI-API-009688) ![SQLite](https://img.shields.io/badge/SQLite-Persistence-003B57) ![Validation](https://img.shields.io/badge/intelligence%20checks-304%2F304-brightgreen) ![Status](https://img.shields.io/badge/status-research%20prototype-orange)

## Overview

DeltaCore is a research prototype for evidence-driven, governed neuro-symbolic intelligence. Built on Python, FastAPI and SQLite, it combines symbolic world models, hypothesis synthesis, active experimentation, autonomous exploration, representation expansion and persistent rule memory.

Its objective is to enable agents to learn from prediction errors, discover missing information, test competing explanations and retain verified knowledge while rejecting unsupported or contradictory updates.

DeltaCore also provides a memory-governed advisory and QA decision engine with regime-isolated rule transfer, replay-gated promotion, contradiction-triggered quarantine, snapshot-based rollback and audit logging. The existing memory architecture includes PII scrubbing before SQLite writes.

> DeltaCore is an experimental intelligence architecture, not a claim of AGI or unrestricted continual learning. V3.7 representation learning has been validated in controlled workflows; persistent adoption and automatic runtime integration remain under development.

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
    K -. Future schema persistence .-> N
```

This diagram describes the architectural components and intended learning lifecycle. The representation-expansion path is currently advisory; not every connection is wired into the live API.

## Core capabilities

| Capability | V3.7 evidence |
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

## V3.7 validation results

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

In the representation benchmark, conflicting evidence was resolved from 36 conflicting pairs to zero by discovering a missing authorization field. The selected model was evaluated on held-out inputs. Multiple hypotheses remained compatible with training evidence; the experiment does not establish unique rule identification. Historical evidence was preserved, and the original legacy model was separately verified at 9/9. Persistent model adoption was not exercised.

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
- These results cover existing rule-memory infrastructure, not persistent V3.7 representation schemas or live API restart recovery.

## Repository structure

```text
app/
├── api/
│   └── advisory.py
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
│   ├── loop.py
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
git switch develop/v3.7
python -m venv .venv
.\.venv\Scripts\Activate.ps1
# Install dependencies using the repository's dependency manifest.
# If requirements.txt is present:
if (Test-Path requirements.txt) { python -m pip install -r requirements.txt }
$env:PYTHONPATH = (Get-Location).Path
python -m py_compile app/api/advisory.py app/memory/db.py
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Configure any required provider credentials locally according to the repository configuration. Never commit credentials or runtime databases. The branch command assumes the V3.7 branch has been published.

Interactive API documentation: http://127.0.0.1:8000/docs

## API usage examples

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

These mechanisms reduce risk within their tested scope; they are not a guarantee of safety or correctness in arbitrary environments. Trusted callbacks and cooperative deadlines are part of the current design.

## Current limitations and roadmap

| Milestone | Status |
|---|---|
| V3.5 — contextual semantic reasoning | Controlled validation complete |
| V3.6 — autonomous discovery, exploration and recovery | Controlled validation complete |
| V3.7 — observation discovery and representation learning | Controlled validation complete |
| V3.7.1 — atomic representation/model adoption and restoration | Planned; existing persistence audit underway |
| Automatic legacy routing and continued learning after restart | Pending |
| Broader live environment and cross-domain evaluation | Pending |

Symbolic search is bounded and does not guarantee discovery of a correct or unique model. The 100-task adaptation workload is synthetic. A prior controlled live GitHub pagination benchmark passed, but a separate legacy pagination-learning experiment did not improve on its 6/8 holdout baseline; additional live verification was blocked by API rate limits. Long-term functional retention across arbitrary domains, persistent representation adoption and production readiness are not established.

## Project vision

Build agents that do more than retrieve prior answers: agents that can recognize insufficient knowledge, seek authorized evidence, revise their explanations, preserve verified learning and make uncertainty explicit.

Repository: [Pradip3011/deltacore-agent](https://github.com/Pradip3011/deltacore-agent)
