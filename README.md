# DeltaCore (`deltacore-agent`)

Autonomous Hypothesis & Cross-Domain Advisory Super-Agent featuring:
- **10-to-3 Divergent-Convergent Engine** with isolated judging (BR-01)
- **Symbolic State Graph** with >=60% context compaction & PII scrubbing (BR-02, BR-03)
- **Executable World Model (EWM)** with sandboxed prediction-error patching
- **Hard Guardrails**: `$0.50` spend kill-switch, loop detection, and HITL write approval (BR-06)

## Local Setup
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest
```
