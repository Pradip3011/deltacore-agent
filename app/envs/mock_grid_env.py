"""Zero-cost local deterministic grid environment for Phase 1 testing."""

from __future__ import annotations

import copy
from typing import Any

from app.envs.base_env import BaseEnvironment

ACTION_DELTAS: dict[str, tuple[int, int]] = {
    "UP": (0, -1),
    "DOWN": (0, 1),
    "LEFT": (-1, 0),
    "RIGHT": (1, 0),
}


class MockGridEnv(BaseEnvironment):
    """Deterministic 2D grid with boundary clamping and blocking walls."""

    def __init__(
        self,
        *,
        width: int = 5,
        height: int = 5,
        start: tuple[int, int] = (0, 0),
        goal: tuple[int, int] = (4, 4),
        walls: list[tuple[int, int]] | None = None,
    ) -> None:
        if width < 2 or height < 2:
            raise ValueError("Grid dimensions must be at least 2x2.")
        self.width = width
        self.height = height
        self.start = start
        self.goal = goal
        self.walls = walls if walls is not None else [(2, 0), (2, 1), (2, 2)]
        self._wall_set = set(self.walls)
        self._x, self._y = self.start
        self._steps = 0

    def reset(self) -> dict[str, Any]:
        self._x, self._y = self.start
        self._steps = 0
        return self.get_state()

    def get_state(self) -> dict[str, Any]:
        return copy.deepcopy(
            {
                "x": self._x,
                "y": self._y,
                "width": self.width,
                "height": self.height,
                "walls": [[wx, wy] for wx, wy in self.walls],
                "goal": [self.goal[0], self.goal[1]],
                "steps": self._steps,
            }
        )

    def valid_actions(self) -> list[str]:
        return list(ACTION_DELTAS.keys())

    def step(self, action: str) -> dict[str, Any]:
        if action not in ACTION_DELTAS:
            raise ValueError(f"Unsupported action {action!r}.")
        dx, dy = ACTION_DELTAS[action]
        nx = max(0, min(self.width - 1, self._x + dx))
        ny = max(0, min(self.height - 1, self._y + dy))
        if (nx, ny) not in self._wall_set:
            self._x, self._y = nx, ny
        self._steps += 1
        return self.get_state()

    def is_goal_reached(self) -> bool:
        return (self._x, self._y) == self.goal