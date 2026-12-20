"""Hierarchical sub-goal decomposition and 2-consecutive-failure course-correction."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Literal

from app.memory.db import compute_regime_signature
from app.pipeline.extractor import ExtractedConstraints

SubGoalStatus = Literal["pending", "completed", "failed", "skipped"]

_MAX_GOAL_NOTES = 10


class SubGoalNotFoundError(LookupError):
    """Raised when updating a sub-goal id that is not present in the plan."""


@dataclass(frozen=True)
class SubGoal:
    """Single executable step inside a hierarchical advisory or operational plan."""

    id: str
    title: str
    objective: str
    strategy: str = "primary"
    status: SubGoalStatus = "pending"
    attempts: int = 0
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class ExecutionPlan:
    """Versioned plan tracking sub-goals, failure streak, and course-correction history."""

    domain: str
    objective: str
    sub_goals: tuple[SubGoal, ...]
    revision: int = 1
    consecutive_failures: int = 0
    replan_history: tuple[str, ...] = ()
    metadata: dict[str, str] = field(default_factory=dict)

    def next_pending(self) -> SubGoal | None:
        for goal in self.sub_goals:
            if goal.status == "pending":
                return goal
        return None

    def is_complete(self) -> bool:
        return self.next_pending() is None and any(
            g.status == "completed" for g in self.sub_goals
        )


class HierarchicalPlanner:
    """Decomposes objectives into sub-goals and replans after 2 consecutive failures."""

    def __init__(self, *, max_consecutive_failures: int = 2) -> None:
        if max_consecutive_failures < 1:
            raise ValueError("max_consecutive_failures must be at least 1.")
        self.max_consecutive_failures = int(max_consecutive_failures)

    def decompose(
        self,
        constraints: ExtractedConstraints,
        *,
        custom_steps: list[tuple[str, str]] | None = None,
    ) -> ExecutionPlan:
        """Create an ordered Phase 1 plan grounded in extracted hard constraints."""
        if custom_steps is not None:
            if not custom_steps:
                raise ValueError("custom_steps cannot be empty.")
            goals: list[SubGoal] = []
            for idx, (title, obj) in enumerate(custom_steps, start=1):
                clean_title = title.strip()
                clean_obj = obj.strip()
                if not clean_title or not clean_obj:
                    raise ValueError("custom_steps entries must have non-empty title and objective.")
                goals.append(SubGoal(id=f"sg-{idx}", title=clean_title, objective=clean_obj))
            goal_tuple = tuple(goals)
        else:
            limit_note = (
                constraints.technical_limits[0]
                if constraints.technical_limits
                else "standard environment limits"
            )
            goal_tuple = (
                SubGoal(
                    id="sg-1",
                    title="Baseline & Constraint Discovery",
                    objective=(
                        f"Measure current {constraints.domain} state within "
                        f"USD {constraints.budget_usd:.2f} and {limit_note}."
                    ),
                ),
                SubGoal(
                    id="sg-2",
                    title="Low-Risk Pilot Execution",
                    objective=(
                        f"Run smallest reversible experiment advancing: {constraints.objective}."
                    ),
                ),
                SubGoal(
                    id="sg-3",
                    title="Verification & Metric Check",
                    objective=(
                        f"Verify pilot outcome against {constraints.timeline} target "
                        f"in {constraints.geography}."
                    ),
                ),
                SubGoal(
                    id="sg-4",
                    title="Rollout Gate & Rule Capture",
                    objective=(
                        "Prepare human-approval package for irreversible actions and record rules."
                    ),
                ),
            )

        regime_sig = compute_regime_signature(constraints.technical_limits)
        return ExecutionPlan(
            domain=constraints.domain,
            objective=constraints.objective,
            sub_goals=goal_tuple,
            metadata={
                "timeline": constraints.timeline,
                "geography": constraints.geography,
                "regime_signature": regime_sig,
            },
        )

    def record_outcome(
        self,
        plan: ExecutionPlan,
        sub_goal_id: str,
        *,
        success: bool,
        detail: str = "",
    ) -> tuple[ExecutionPlan, bool]:
        """Update sub-goal status and trigger course-correction on consecutive failure cap."""
        target_index: int | None = None
        for idx, goal in enumerate(plan.sub_goals):
            if goal.id == sub_goal_id:
                target_index = idx
                break
        if target_index is None:
            raise SubGoalNotFoundError(f"Sub-goal '{sub_goal_id}' not found in plan.")

        target = plan.sub_goals[target_index]
        updated_notes = (
            (*target.notes, detail.strip())[-_MAX_GOAL_NOTES:]
            if detail and detail.strip()
            else target.notes
        )
        updated_goal = replace(
            target,
            attempts=target.attempts + 1,
            status="completed" if success else target.status,
            notes=updated_notes,
        )

        goals_list = list(plan.sub_goals)
        goals_list[target_index] = updated_goal
        meta_copy = dict(plan.metadata)

        if success:
            return (
                replace(
                    plan,
                    sub_goals=tuple(goals_list),
                    consecutive_failures=0,
                    metadata=meta_copy,
                ),
                False,
            )

        new_streak = plan.consecutive_failures + 1
        if new_streak < self.max_consecutive_failures:
            return (
                replace(
                    plan,
                    sub_goals=tuple(goals_list),
                    consecutive_failures=new_streak,
                    metadata=meta_copy,
                ),
                False,
            )

        # Course-correction triggered: retire stalled goal and insert an alternate strategy step.
        reason = detail.strip() or "repeated execution failure"
        failed_goal = replace(updated_goal, status="failed")
        goals_list[target_index] = failed_goal

        new_revision = plan.revision + 1
        recovery_id = f"{failed_goal.id}-r{new_revision}"
        recovery_goal = SubGoal(
            id=recovery_id,
            title=f"Fallback: Isolate & Pivot ({failed_goal.title})",
            objective=(
                f"Alternate approach after {new_streak} consecutive failures on "
                f"'{failed_goal.title}': isolate root blocker and run reduced-scope validation."
            ),
            strategy="course_corrected",
        )
        goals_list.insert(target_index + 1, recovery_goal)

        history_entry = (
            f"rev-{new_revision}: pivoted after {new_streak} consecutive failures on "
            f"{failed_goal.id} ({reason})"
        )
        return (
            replace(
                plan,
                sub_goals=tuple(goals_list),
                revision=new_revision,
                consecutive_failures=0,
                replan_history=(*plan.replan_history, history_entry),
                metadata=meta_copy,
            ),
            True,
        )