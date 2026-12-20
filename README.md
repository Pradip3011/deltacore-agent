# deltacore-agent

`deltacore-agent` is a memory-governed advisory and QA decision engine built on FastAPI and SQLite. It enforces **regime-isolated rule transfer**, **replay-gated rule promotion**, **contradiction-triggered quarantine**, **snapshot-based rollback**, and **end-to-end audit logging** with PII scrubbing on every write path.

---

## Core Architecture

```text
app/
├── api/
│   └── advisory.py            # /v1/advisory, /v1/rules/{rule_id}/promote|quarantine|rollback
├── core/
│   └── guardrails.py          # State hashing and input/output guardrails
├── memory/
│   ├── db.py                  # Thread-safe SQLite persistence (DeltaCoreDB, SQLiteTransitionStore)
│   ├── pii_scrubber.py        # Automatic PII scrubbing before SQLite writes
│   ├── state_graph.py         # SymbolicStateGraph rule storage & matching
│   ├── rule_revision.py       # Snapshot creation and rule revision helpers
│   ├── consolidator.py        # Memory consolidation across sessions
│   └── contradiction_hook.py  # Contradiction detection and quarantine triggers
├── pipeline/
│   ├── orchestrator.py        # End-to-end advisory pipeline orchestration
│   ├── generator.py           # Candidate generation with rollback/canary constraints
│   └── judge.py               # Candidate scoring and resilience evaluation
└── schemas.py                 # Pydantic request/response contracts (AdvisoryRequest, RuleActionResponse, ...)
benchmarks/
└── run_ab_benchmark.py        # A/B benchmark runner across regimes
scripts/                       # Local helper scripts
workspace/
└── deltacore.db               # Runtime SQLite database (auto-created; do not commit)

# Activate virtual environment (Windows PowerShell)
.venv\Scripts\Activate.ps1

# Verify syntax after edits
python -m py_compile app/api/advisory.py app/memory/db.py

# Start the FastAPI server
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000

API Usage Examples (PowerShell)

@'
import httpx

r = httpx.post(
    "[http://127.0.0.1:8000/v1/advisory](http://127.0.0.1:8000/v1/advisory)",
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
print("STATUS:", r.status_code, "REGIME:", diag.get("regime_signature"), "TRANSFERRED:", diag.get("transferred_rule_count"))
for s in data.get("top_solutions", []):
    print(f"- {s['id']} | {s['score']['overall']} | {s['first_experiment']}")
'@ | python -

Quarantine & Rollback a Rule

@'
import httpx

rule_id = "cs-halt-unknown-gate-1"
q = httpx.post(
    f"[http://127.0.0.1:8000/v1/rules/](http://127.0.0.1:8000/v1/rules/){rule_id}/quarantine",
    timeout=30.0,
    json={"reason": "missing UNKNOWN exit bound", "run_id": "rollback-audit-smoke-1"},
)
print("QUARANTINE:", q.status_code, q.json())

rb = httpx.post(f"[http://127.0.0.1:8000/v1/rules/](http://127.0.0.1:8000/v1/rules/){rule_id}/rollback", timeout=30.0)
print("ROLLBACK:", rb.status_code, rb.json())
'@ | python -

Inspect Recent Audit Events

@'
import sqlite3

with sqlite3.connect("workspace/deltacore.db") as conn:
    rows = conn.execute(
        """
        SELECT id, event_type, session_id, run_id, created_at
        FROM audit_logs
        ORDER BY id DESC
        LIMIT 12
        """
    ).fetchall()
    for row in rows:
        print(row)
'@ | python -

-------------------------------------------------------------------------------------------------

Business Requirements Document (BRD): Autonomous Hypothesis & Cross-Domain Advisory Super-Agent
1. Executive Summary & Product Vision
This document defines the business and functional requirements for a next-generation, cross-domain Advisory Super-Agent designed to bridge practical problem-solving with foundational Artificial General Intelligence (AGI) research.

Instead of attempting to build an unconstrained, monolithic "do-everything" agent that fails on real-world permissions and safety limits, the system operates as a Human-in-the-Loop Scientific Reasoning Engine. For any complex problem—or unknown interactive environment—the agent generates 10 diverse candidate solutions/hypotheses, rigorously filters them down to the Top 3 realistic, verifiable options, and continuously updates an external Symbolic State Memory to overcome the core technical bottlenecks blocking AGI today.
