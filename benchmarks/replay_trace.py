"""Strict JSON trace schema validator and deterministic replay utility."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.core.guardrails import compute_state_hash
from app.envs.mock_grid_env import MockGridEnv
from app.memory.pii_scrubber import PIIScrubber

TraceEventType = Literal["observe", "predict", "act", "patch", "verify", "complete", "abort"]


class TraceEvent(BaseModel):
    """Single validated event recorded during an environment run."""

    model_config = ConfigDict(extra="forbid")

    step_index: int = Field(..., ge=0)
    event_type: TraceEventType
    action: str | None = None
    state: dict[str, Any]
    predicted_state: dict[str, Any] | None = None
    cost_usd: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    model_version: int = Field(default=1, ge=1)
    state_hash: str = Field(..., min_length=64, max_length=64)


class RunTrace(BaseModel):
    """Strict schema for replayable DeltaCore benchmark traces."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0"] = "1.0"
    trace_id: str = Field(..., min_length=1, max_length=128)
    agent: str = Field(..., min_length=1, max_length=64)
    env_id: str = Field(..., min_length=1, max_length=128)
    seed: int
    max_cost_usd: float = Field(default=0.50, gt=0.0, allow_inf_nan=False)
    total_cost_usd: float = Field(..., ge=0.0, allow_inf_nan=False)
    goal_reached: bool
    move_count: int = Field(..., ge=0)
    events: list[TraceEvent] = Field(..., min_length=1)

    @model_validator(mode="after")
    def validate_integrity(self) -> RunTrace:
        cost_sum = 0.0
        for expected_idx, event in enumerate(self.events):
            if event.step_index != expected_idx:
                raise ValueError(
                    f"Non-sequential step_index: expected {expected_idx}, got {event.step_index}."
                )
            computed = compute_state_hash(event.state)
            if event.state_hash != computed:
                raise ValueError(
                    f"State hash mismatch at step_index={event.step_index}."
                )
            cost_sum += event.cost_usd

        if not math.isclose(cost_sum, self.total_cost_usd, abs_tol=1e-6):
            raise ValueError(
                f"total_cost_usd ({self.total_cost_usd}) does not match "
                f"event cost sum ({cost_sum})."
            )
        if self.total_cost_usd > self.max_cost_usd + 1e-9:
            raise ValueError(
                f"total_cost_usd ({self.total_cost_usd}) exceeds "
                f"max_cost_usd ({self.max_cost_usd})."
            )
        return self


@dataclass(frozen=True)
class ReplayReport:
    """Result of deterministically replaying a recorded trace against MockGridEnv."""

    trace_id: str
    matched: bool
    steps_replayed: int
    first_mismatch: str = ""


def build_trace_event(
    *,
    step_index: int,
    event_type: TraceEventType,
    state: dict[str, Any],
    action: str | None = None,
    predicted_state: dict[str, Any] | None = None,
    cost_usd: float = 0.0,
    model_version: int = 1,
    scrubber: PIIScrubber | None = None,
) -> TraceEvent:
    """Construct a scrubbed, hash-stamped TraceEvent."""
    active_scrubber = scrubber or PIIScrubber()
    clean_state = active_scrubber.scrub_value(state).value
    clean_pred = (
        active_scrubber.scrub_value(predicted_state).value
        if predicted_state is not None
        else None
    )
    clean_action = (
        str(active_scrubber.scrub_text(action).value) if action is not None else None
    )
    return TraceEvent(
        step_index=step_index,
        event_type=event_type,
        action=clean_action,
        state=clean_state,
        predicted_state=clean_pred,
        cost_usd=cost_usd,
        model_version=model_version,
        state_hash=compute_state_hash(clean_state),
    )


def save_trace(trace: RunTrace, path: str | Path) -> Path:
    """Write a validated RunTrace to disk as formatted JSON."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(trace.model_dump(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return out_path


def load_and_validate_trace(path: str | Path) -> RunTrace:
    """Load JSON from disk and enforce strict RunTrace schema and hash integrity."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return RunTrace.model_validate(raw)


def replay_grid_trace(trace: RunTrace, env: MockGridEnv) -> ReplayReport:
    """Deterministically replay all 'act' events of a RunTrace against a fresh MockGridEnv."""
    initial_state = env.reset()
    first = trace.events[0]
    if first.event_type == "observe" and first.state != initial_state:
        return ReplayReport(
            trace_id=trace.trace_id,
            matched=False,
            steps_replayed=0,
            first_mismatch=f"Initial state mismatch: expected {first.state}, got {initial_state}.",
        )

    replayed = 0
    for event in trace.events:
        if event.event_type != "act":
            continue
        if not event.action:
            return ReplayReport(
                trace_id=trace.trace_id,
                matched=False,
                steps_replayed=replayed,
                first_mismatch=f"Missing action at step_index={event.step_index}.",
            )
        actual = env.step(event.action)
        replayed += 1
        if actual != event.state:
            return ReplayReport(
                trace_id=trace.trace_id,
                matched=False,
                steps_replayed=replayed,
                first_mismatch=(
                    f"Mismatch at step_index={event.step_index} action={event.action}: "
                    f"expected {event.state}, got {actual}."
                ),
            )

    return ReplayReport(trace_id=trace.trace_id, matched=True, steps_replayed=replayed)