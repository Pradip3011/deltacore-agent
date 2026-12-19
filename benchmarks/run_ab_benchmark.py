"""Automated A/B benchmark: Baseline vs. DeltaCore (win rate, moves, cost <= $0.50)."""

from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

from app.config import Settings
from app.core.guardrails import GuardrailEngine
from app.core.llm_router import LLMRouter, MockLLMBackend
from app.envs.mock_grid_env import ACTION_DELTAS, MockGridEnv
from app.memory.db import DeltaCoreDB, SQLiteTransitionStore
from app.world_model.loop import PredictionErrorController
from app.world_model.patcher import ModelPatcher
from benchmarks.replay_trace import RunTrace, build_trace_event, save_trace

DEFAULT_GRID_CONFIGS: tuple[dict[str, Any], ...] = (
    {
        "env_id": "grid-wall-top",
        "width": 5,
        "height": 5,
        "start": (0, 0),
        "goal": (4, 4),
        "walls": [(2, 0), (2, 1), (2, 2)],
    },
    {
        "env_id": "grid-corridor",
        "width": 6,
        "height": 5,
        "start": (0, 2),
        "goal": (5, 2),
        "walls": [(2, 0), (2, 1), (2, 2), (2, 3), (4, 1), (4, 2), (4, 3), (4, 4)],
    },
    {
        "env_id": "grid-split-gate",
        "width": 6,
        "height": 6,
        "start": (0, 0),
        "goal": (5, 5),
        "walls": [(3, 0), (3, 1), (3, 2), (3, 3), (1, 4), (2, 4)],
    },
)


@dataclass(frozen=True)
class AgentBenchmarkMetrics:
    """Aggregate outcome metrics across a seeded grid benchmark suite."""

    agent: str
    runs: int
    wins: int
    win_rate: float
    avg_moves: float
    total_cost_usd: float
    max_single_run_cost_usd: float
    budget_cap_respected: bool


@dataclass(frozen=True)
class ABBenchmarkReport:
    """Comparison report between the stateless baseline and DeltaCore."""

    seed: int
    max_run_cost_usd: float
    baseline: AgentBenchmarkMetrics
    deltacore: AgentBenchmarkMetrics
    traces_written: tuple[str, ...] = ()


def _make_env(config: dict[str, Any]) -> MockGridEnv:
    return MockGridEnv(
        width=int(config["width"]),
        height=int(config["height"]),
        start=tuple(config["start"]),
        goal=tuple(config["goal"]),
        walls=[tuple(w) for w in config["walls"]],
    )


def _greedy_manhattan_action(state: dict[str, Any]) -> str:
    x, y = int(state["x"]), int(state["y"])
    gx, gy = int(state["goal"][0]), int(state["goal"][1])
    if x < gx:
        return "RIGHT"
    if x > gx:
        return "LEFT"
    if y < gy:
        return "DOWN"
    return "UP"


def _bfs_next_action(
    state: dict[str, Any],
    discovered_walls: set[tuple[int, int]],
) -> str:
    """Plan shortest path using only bounds and obstacles discovered from prediction errors."""
    start = (int(state["x"]), int(state["y"]))
    goal = (int(state["goal"][0]), int(state["goal"][1]))
    width, height = int(state["width"]), int(state["height"])

    if start == goal:
        return "UP"

    queue: deque[tuple[tuple[int, int], str | None]] = deque([(start, None)])
    visited: set[tuple[int, int]] = {start}
    while queue:
        (cx, cy), first_action = queue.popleft()
        for action, (dx, dy) in ACTION_DELTAS.items():
            nx, ny = cx + dx, cy + dy
            if not (0 <= nx < width and 0 <= ny < height):
                continue
            nxt = (nx, ny)
            if nxt in visited or nxt in discovered_walls:
                continue
            chosen = action if first_action is None else first_action
            if nxt == goal:
                return chosen
            visited.add(nxt)
            queue.append((nxt, chosen))

    return _greedy_manhattan_action(state)


def run_baseline_episode(
    config: dict[str, Any],
    *,
    seed: int,
    max_moves: int = 30,
    max_run_cost_usd: float = 0.50,
) -> RunTrace:
    """Run greedy stateless baseline (no world-model patching or obstacle memory)."""
    env = _make_env(config)
    state = env.reset()
    events = [build_trace_event(step_index=0, event_type="observe", state=state)]
    moves = 0

    while moves < max_moves and not env.is_goal_reached():
        action = _greedy_manhattan_action(state)
        state = env.step(action)
        moves += 1
        events.append(
            build_trace_event(
                step_index=len(events),
                event_type="act",
                action=action,
                state=state,
                cost_usd=0.0,
            )
        )

    events.append(
        build_trace_event(
            step_index=len(events),
            event_type="complete" if env.is_goal_reached() else "abort",
            state=state,
        )
    )
    return RunTrace(
        trace_id=f"baseline-{config['env_id']}-s{seed}",
        agent="baseline",
        env_id=str(config["env_id"]),
        seed=seed,
        max_cost_usd=max_run_cost_usd,
        total_cost_usd=0.0,
        goal_reached=env.is_goal_reached(),
        move_count=moves,
        events=events,
    )


async def run_deltacore_episode(
    config: dict[str, Any],
    *,
    seed: int,
    models_dir: Path,
    max_moves: int = 30,
    max_run_cost_usd: float = 0.50,
) -> RunTrace:
    """Run DeltaCore EWM loop with prediction-error patching and discovered obstacle graph."""
    env = _make_env(config)
    initial_state = env.reset()
    cfg = Settings(_env_file=None, deltacore_env="benchmark", llm_provider="mock")
    guardrails = GuardrailEngine(max_run_cost_usd=Decimal(str(max_run_cost_usd)))
    db = DeltaCoreDB("sqlite:///:memory:")
    try:
        store = SQLiteTransitionStore(db, env_id=str(config["env_id"]))
        router = LLMRouter(settings=cfg, backend=MockLLMBackend())
        run_id = f"deltacore-{config['env_id']}-s{seed}"
        controller = PredictionErrorController(
            env=env,
            patcher=ModelPatcher(router),
            guardrails=guardrails,
            models_dir=models_dir / str(config["env_id"]),
            transition_store=store,
            run_id=run_id,
            mdl_refactor_interval=0,
        )

        discovered_walls: set[tuple[int, int]] = set()
        events = [
            build_trace_event(
                step_index=0,
                event_type="observe",
                state=initial_state,
                model_version=controller.model_version,
            )
        ]
        moves = 0

        while moves < max_moves and not env.is_goal_reached():
            current = env.get_state()
            action = _bfs_next_action(current, discovered_walls)
            outcome = await controller.step_and_learn(action)
            moves += 1

            dx, dy = ACTION_DELTAS[action]
            intended = (
                max(0, min(int(current["width"]) - 1, int(current["x"]) + dx)),
                max(0, min(int(current["height"]) - 1, int(current["y"]) + dy)),
            )
            actual_pos = (int(outcome.actual_state["x"]), int(outcome.actual_state["y"]))
            if intended != actual_pos:
                discovered_walls.add(intended)

            events.append(
                build_trace_event(
                    step_index=len(events),
                    event_type="act",
                    action=action,
                    state=outcome.actual_state,
                    predicted_state=outcome.predicted_state,
                    model_version=outcome.model_version,
                    cost_usd=0.0,
                )
            )
            if outcome.patched:
                events.append(
                    build_trace_event(
                        step_index=len(events),
                        event_type="patch",
                        state=outcome.actual_state,
                        model_version=outcome.model_version,
                        cost_usd=0.0,
                    )
                )

        events.append(
            build_trace_event(
                step_index=len(events),
                event_type="complete" if env.is_goal_reached() else "abort",
                state=env.get_state(),
                model_version=controller.model_version,
            )
        )
        total_cost = float(guardrails.get_run_cost(run_id))
        return RunTrace(
            trace_id=run_id,
            agent="deltacore",
            env_id=str(config["env_id"]),
            seed=seed,
            max_cost_usd=max_run_cost_usd,
            total_cost_usd=total_cost,
            goal_reached=env.is_goal_reached(),
            move_count=moves,
            events=events,
        )
    finally:
        db.close()


def _summarize(
    agent: str,
    traces: list[RunTrace],
    max_run_cost_usd: float,
) -> AgentBenchmarkMetrics:
    runs = len(traces)
    wins = sum(1 for t in traces if t.goal_reached)
    total_moves = sum(t.move_count for t in traces)
    total_cost = sum(t.total_cost_usd for t in traces)
    max_cost = max((t.total_cost_usd for t in traces), default=0.0)
    return AgentBenchmarkMetrics(
        agent=agent,
        runs=runs,
        wins=wins,
        win_rate=round(wins / runs, 4) if runs else 0.0,
        avg_moves=round(total_moves / runs, 2) if runs else 0.0,
        total_cost_usd=round(total_cost, 4),
        max_single_run_cost_usd=round(max_cost, 4),
        budget_cap_respected=max_cost <= max_run_cost_usd,
    )


async def run_ab_benchmark(
    configs: tuple[dict[str, Any], ...] | list[dict[str, Any]] = DEFAULT_GRID_CONFIGS,
    *,
    seed: int = 42,
    max_moves: int = 30,
    max_run_cost_usd: float = 0.50,
    models_dir: str | Path = "workspace/models/benchmark",
    traces_dir: str | Path | None = None,
) -> tuple[ABBenchmarkReport, list[RunTrace], list[RunTrace]]:
    """Execute Baseline vs. DeltaCore across the same grid suite and optionally save traces."""
    baseline_traces = [
        run_baseline_episode(
            cfg,
            seed=seed,
            max_moves=max_moves,
            max_run_cost_usd=max_run_cost_usd,
        )
        for cfg in configs
    ]
    deltacore_traces = [
        await run_deltacore_episode(
            cfg,
            seed=seed,
            models_dir=Path(models_dir),
            max_moves=max_moves,
            max_run_cost_usd=max_run_cost_usd,
        )
        for cfg in configs
    ]

    written: list[str] = []
    if traces_dir is not None:
        out_dir = Path(traces_dir)
        for trace in (*baseline_traces, *deltacore_traces):
            path = save_trace(trace, out_dir / f"{trace.trace_id}.json")
            written.append(str(path))

    report = ABBenchmarkReport(
        seed=seed,
        max_run_cost_usd=max_run_cost_usd,
        baseline=_summarize("baseline", baseline_traces, max_run_cost_usd),
        deltacore=_summarize("deltacore", deltacore_traces, max_run_cost_usd),
        traces_written=tuple(written),
    )
    return report, baseline_traces, deltacore_traces


def main() -> None:
    report, _, _ = asyncio.run(run_ab_benchmark(traces_dir="workspace/traces"))
    print(f"A/B Benchmark (seed={report.seed}, cap=${report.max_run_cost_usd:.2f})")
    for metrics in (report.baseline, report.deltacore):
        print(
            f"- {metrics.agent}: wins={metrics.wins}/{metrics.runs} "
            f"({metrics.win_rate:.0%}), avg_moves={metrics.avg_moves}, "
            f"max_cost=${metrics.max_single_run_cost_usd:.2f}, "
            f"cap_ok={metrics.budget_cap_respected}"
        )


if __name__ == "__main__":
    main()