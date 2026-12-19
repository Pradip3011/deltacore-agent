"""Abstract environment interface for pluggable domains."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class BaseEnvironment(ABC):
    """Common contract for local mock envs and future ARC-AGI-3 SDK adapters."""

    @abstractmethod
    def reset(self) -> dict[str, Any]:
        """Reset environment to its initial state and return a JSON-serializable copy."""

    @abstractmethod
    def get_state(self) -> dict[str, Any]:
        """Return a deep copy of the current JSON-serializable environment state."""

    @abstractmethod
    def valid_actions(self) -> list[str]:
        """Return the ordered list of valid discrete action names."""

    @abstractmethod
    def step(self, action: str) -> dict[str, Any]:
        """Execute one action and return the next JSON-serializable state."""

    @abstractmethod
    def is_goal_reached(self) -> bool:
        """Return True if the environment has reached its completion state."""