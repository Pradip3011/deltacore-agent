"""P1 tests: Scenario_04, Scenario_07, Scenario_08 (re-plan, MCP, concurrency, benchmark)."""

from __future__ import annotations

import asyncio
import json
from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.config import Settings
from app.core.guardrails import GuardrailEngine
from app.core.llm_router import LLMRouter, MockLLMBackend
from app.envs.mock_grid_env import MockGridEnv
from app.mcp.registry import MCPRegistry
from app.mcp.verifier_tool import LiveVerifierTool, MockToolInvoker
from app.memory.db import DeltaCoreDB
from app.memory.state_graph import SymbolicStateGraph
from app.pipeline.extractor import ConstraintExtractor
from app.pipeline.orchestrator import AdvisoryOrchestrator
from app.pipeline.planner import HierarchicalPlanner, SubGoalNotFoundError
from app.schemas import AdvisoryRequest
from benchmarks.replay_trace import (
    RunTrace,
    load_and_validate_trace,
    replay_grid_trace,
)
from benchmarks.run_ab_benchmark import run_ab_benchmark
from tests.fixtures.payloads import (
    SAMPLE_MCP_CONFIG,
    SEEDED_GRID_CONFIGS,
    VALID_ADVISORY_PAYLOAD,
)


def test_planner_decomposes_and_replans_after_two_consecutive_failures() -> None:
    constraints = ConstraintExtractor().extract(AdvisoryRequest(**VALID_ADVISORY_PAYLOAD))
    planner = HierarchicalPlanner(max_consecutive_failures=2)
    plan = planner.decompose(constraints)

    assert len(plan.sub_goals) == 4
    assert plan.revision == 1
    assert plan.next_pending() is not None
    assert plan.next_pending().id == "sg-1"

    # Failure 1 increments streak without pivoting yet.
    plan, replanned_1 = planner.record_outcome(
        plan, "sg-1", success=False, detail="timeout reading billing export"
    )
    assert replanned_1 is False
    assert plan.consecutive_failures == 1
    assert plan.revision == 1

    # Failure 2 triggers course correction and inserts an alternate strategy step.
    plan, replanned_2 = planner.record_outcome(
        plan, "sg-1", success=False, detail="permission denied on billing export"
    )
    assert replanned_2 is True
    assert plan.revision == 2
    assert plan.consecutive_failures == 0
    assert len(plan.replan_history) == 1
    assert plan.sub_goals[0].status == "failed"
    assert plan.next_pending() is not None
    assert plan.next_pending().strategy == "course_corrected"

    with pytest.raises(SubGoalNotFoundError):
        planner.record_outcome(plan, "missing-sg", success=True)


def test_planner_resets_failure_streak_on_success() -> None:
    constraints = ConstraintExtractor().extract(AdvisoryRequest(**VALID_ADVISORY_PAYLOAD))
    planner = HierarchicalPlanner(max_consecutive_failures=2)
    plan = planner.decompose(constraints)

    plan, _ = planner.record_outcome(plan, "sg-1", success=False, detail="transient error")
    assert plan.consecutive_failures == 1

    plan, replanned = planner.record_outcome(plan, "sg-1", success=True, detail="ok")
    assert replanned is False
    assert plan.consecutive_failures == 0
    assert plan.next_pending() is not None
    assert plan.next_pending().id == "sg-2"


def test_mcp_registry_loads_config_file_without_core_changes(tmp_path: Path) -> None:
    cfg_path = tmp_path / "mcp_servers.json"
    cfg_path.write_text(json.dumps(SAMPLE_MCP_CONFIG), encoding="utf-8")

    registry = MCPRegistry.from_json_file(cfg_path)
    assert [s.name for s in registry.list_enabled_servers()] == [
        "fact-checker",
        "restricted-ops",
    ]
    assert [t.name for t in registry.list_tools(mode="verify")] == ["check_pricing"]
    assert registry.resolve_tool("hidden_tool") is None
    assert registry.resolve_tool("delete_cluster") is None


@pytest.mark.asyncio
async def test_mcp_verifier_penalizes_timeout_and_unavailable_without_hallucinating() -> None:
    registry = MCPRegistry.from_config_dict(SAMPLE_MCP_CONFIG)

    ok_invoker = MockToolInvoker(
        {
            "check_pricing": lambda payload: {
                "verified": True,
                "evidence": {"claim_checked": payload["claim"], "monthly_usd": 120},
                "message": "Confirmed via pricing catalog.",
            }
        }
    )
    ok_verifier = LiveVerifierTool(registry, ok_invoker)
    ok_res = await ok_verifier.verify_claim("check_pricing", "Instance costs $120/mo")
    assert ok_res.verified is True
    assert ok_res.status == "verified"
    assert ok_res.confidence_penalty == 0.0
    assert ok_verifier.apply_penalty(9.0, ok_res) == 9.0

    slow_invoker = MockToolInvoker(simulated_delay_sec=0.3)
    slow_verifier = LiveVerifierTool(registry, slow_invoker)
    to_res = await slow_verifier.verify_claim(
        "check_pricing",
        "Instance costs $5/mo",
        timeout_override_sec=0.05,
    )
    assert to_res.verified is False
    assert to_res.status == "timeout"
    assert to_res.confidence_penalty == 0.35
    assert slow_verifier.apply_penalty(10.0, to_res) == 6.5

    unavail = await ok_verifier.verify_claim("delete_cluster", "Cluster deleted")
    assert unavail.verified is False
    assert unavail.status == "unavailable"
    assert unavail.confidence_penalty == 0.40


@pytest.mark.asyncio
async def test_concurrent_advisory_runs_stay_isolated(
    test_settings: Settings,
    test_db: DeltaCoreDB,
) -> None:
    guardrails = GuardrailEngine(max_run_cost_usd=Decimal("0.50"))
    router = LLMRouter(settings=test_settings, backend=MockLLMBackend())
    orchestrator = AdvisoryOrchestrator(router=router, guardrails=guardrails, max_retries=3)
    graph = SymbolicStateGraph(test_db)

    async def _run_one(idx: int):
        req = AdvisoryRequest(
            domain=f"Domain-{idx}",
            objective=f"Improve reliability for workflow {idx}.",
            budget=200.0 + idx * 50.0,
            timeline="14 days",
        )
        run_id = f"concurrent-run-{idx}"
        resp = await orchestrator.run(req, run_id=run_id)
        graph.record_rule(
            domain=req.domain,
            condition_pattern=f"bottleneck-{idx}",
            action_rule=f"mitigate-{idx}",
            source_session_id=f"sess-{idx}",
        )
        return run_id, resp

    results = await asyncio.gather(*[_run_one(i) for i in range(5)])
    run_ids = [rid for rid, _ in results]
    assert len(set(run_ids)) == 5
    for idx, (rid, resp) in enumerate(results):
        assert resp.run_id == rid
        assert resp.status == "completed"
        assert resp.diagnostics["domain"] == f"Domain-{idx}"
        assert len(graph.get_active_rules(f"Domain-{idx}", include_global=False)) == 1


@pytest.mark.asyncio
async def test_ab_benchmark_beats_baseline_and_replays_trace_deterministically(
    tmp_path: Path,
) -> None:
    traces_dir = tmp_path / "traces"
    models_dir = tmp_path / "models"
    report, _baseline_traces, deltacore_traces = await run_ab_benchmark(
        SEEDED_GRID_CONFIGS,
        seed=42,
        max_moves=30,
        max_run_cost_usd=0.50,
        models_dir=models_dir,
        traces_dir=traces_dir,
    )

    assert report.deltacore.runs == len(SEEDED_GRID_CONFIGS)
    assert report.deltacore.wins == len(SEEDED_GRID_CONFIGS)
    assert report.deltacore.win_rate > report.baseline.win_rate
    assert report.deltacore.avg_moves < report.baseline.avg_moves
    assert report.deltacore.max_single_run_cost_usd <= 0.50
    assert report.deltacore.budget_cap_respected is True
    assert len(report.traces_written) == len(SEEDED_GRID_CONFIGS) * 2

    for cfg, trace in zip(SEEDED_GRID_CONFIGS, deltacore_traces, strict=True):
        trace_path = traces_dir / f"{trace.trace_id}.json"
        loaded = load_and_validate_trace(trace_path)
        fresh_env = MockGridEnv(
            width=int(cfg["width"]),
            height=int(cfg["height"]),
            start=tuple(cfg["start"]),
            goal=tuple(cfg["goal"]),
            walls=[tuple(w) for w in cfg["walls"]],
        )
        replay = replay_grid_trace(loaded, fresh_env)
        assert replay.matched is True
        assert replay.steps_replayed == trace.move_count
        assert fresh_env.is_goal_reached() is True


@pytest.mark.asyncio
async def test_trace_schema_rejects_tampered_hash_and_cost_overrun(tmp_path: Path) -> None:
    _, _, deltacore_traces = await run_ab_benchmark(
        (SEEDED_GRID_CONFIGS[0],),
        seed=7,
        models_dir=tmp_path / "models",
    )
    valid_dict = deltacore_traces[0].model_dump()

    tampered_hash = json.loads(json.dumps(valid_dict))
    tampered_hash["events"][0]["state_hash"] = "0" * 64
    with pytest.raises(ValidationError, match="State hash mismatch"):
        RunTrace.model_validate(tampered_hash)

    over_budget = json.loads(json.dumps(valid_dict))
    over_budget["events"][0]["cost_usd"] = 0.60
    over_budget["total_cost_usd"] = 0.60
    with pytest.raises(ValidationError, match="exceeds max_cost_usd"):
        RunTrace.model_validate(over_budget)

    non_sequential = json.loads(json.dumps(valid_dict))
    non_sequential["events"][1]["step_index"] = 99
    with pytest.raises(ValidationError, match="Non-sequential step_index"):
        RunTrace.model_validate(non_sequential)