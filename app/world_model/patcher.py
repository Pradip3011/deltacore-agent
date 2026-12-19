"""Rewrites world_model_vN.py on prediction error and performs periodic MDL compression."""

from __future__ import annotations

import json
import re
from typing import Any

from app.core.guardrails import GuardrailEngine
from app.core.llm_router import LLMRequest, LLMRouter

_FENCE_RE = re.compile(r"^```(?:python)?\s*|\s*```$", re.MULTILINE)

_MOCK_WALL_ONLY_MODEL = '''# Patched world model v1 (blocks walls, ignores outer bounds).

def predict_next_state(state, action):
    deltas = {
        "UP": (0, -1),
        "DOWN": (0, 1),
        "LEFT": (-1, 0),
        "RIGHT": (1, 0),
    }
    dx, dy = deltas.get(action, (0, 0))
    nx = state["x"] + dx
    ny = state["y"] + dy
    if [nx, ny] in state["walls"]:
        nx, ny = state["x"], state["y"]
    return {
        "x": nx,
        "y": ny,
        "width": state["width"],
        "height": state["height"],
        "walls": [list(w) for w in state["walls"]],
        "goal": list(state["goal"]),
        "steps": state["steps"] + 1,
    }


def is_goal_reached(state):
    return [state["x"], state["y"]] == state["goal"]
'''

_MOCK_CLAMP_AND_WALL_MODEL = '''# Verified executable world model (grid bounds + walls).

def predict_next_state(state, action):
    deltas = {
        "UP": (0, -1),
        "DOWN": (0, 1),
        "LEFT": (-1, 0),
        "RIGHT": (1, 0),
    }
    dx, dy = deltas.get(action, (0, 0))
    nx = max(0, min(state["width"] - 1, state["x"] + dx))
    ny = max(0, min(state["height"] - 1, state["y"] + dy))
    if [nx, ny] in state["walls"]:
        nx, ny = state["x"], state["y"]
    return {
        "x": nx,
        "y": ny,
        "width": state["width"],
        "height": state["height"],
        "walls": [list(w) for w in state["walls"]],
        "goal": list(state["goal"]),
        "steps": state["steps"] + 1,
    }


def is_goal_reached(state):
    return [state["x"], state["y"]] == state["goal"]
'''

_MOCK_MDL_COMPACT_MODEL = '''# MDL-compressed executable world model.

def predict_next_state(s, a):
    dx, dy = {"UP": (0, -1), "DOWN": (0, 1), "LEFT": (-1, 0), "RIGHT": (1, 0)}.get(a, (0, 0))
    nx = max(0, min(s["width"] - 1, s["x"] + dx))
    ny = max(0, min(s["height"] - 1, s["y"] + dy))
    x, y = (s["x"], s["y"]) if [nx, ny] in s["walls"] else (nx, ny)
    return {**s, "x": x, "y": y, "steps": s["steps"] + 1}


def is_goal_reached(s):
    return [s["x"], s["y"]] == s["goal"]
'''


def _strip_code_fences(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = _FENCE_RE.sub("", stripped).strip()
    return stripped


def _extract_code_from_response(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("{"):
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, dict) and "code" in parsed:
                return _strip_code_fences(str(parsed["code"]))
        except json.JSONDecodeError:
            pass
    return _strip_code_fences(stripped)


def effective_code_length(code: str) -> int:
    """Measure non-blank, non-comment characters as a lightweight MDL proxy."""
    lines = [
        line.strip()
        for line in code.splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    return sum(len(line) for line in lines)


def _mock_patch_code(transitions: list[dict[str, Any]]) -> str:
    """Select progressive mock patches based on which failures appeared in history."""
    for item in transitions:
        s = item["state"]
        ns = item["next_state"]
        if (
            (item["action"] == "LEFT" and s["x"] == 0 and ns["x"] == 0)
            or (item["action"] == "RIGHT" and s["x"] == s["width"] - 1 and ns["x"] == s["x"])
            or (item["action"] == "UP" and s["y"] == 0 and ns["y"] == 0)
            or (item["action"] == "DOWN" and s["y"] == s["height"] - 1 and ns["y"] == s["y"])
        ):
            return _MOCK_CLAMP_AND_WALL_MODEL
    return _MOCK_WALL_ONLY_MODEL


class ModelPatcher:
    """Proposes updated world_model_vN.py patches and MDL refactors via LLMRouter."""

    def __init__(self, router: LLMRouter) -> None:
        self.router = router

    async def propose_patch(
        self,
        current_code: str,
        transitions: list[dict[str, Any]],
        diff_report: str,
        *,
        run_id: str,
        guardrails: GuardrailEngine,
        attempt: int = 1,
    ) -> str:
        system_prompt = (
            "Rewrite the pure Python world model so predict_next_state(state, action) matches "
            "all recorded transitions with zero imports. Return JSON with key 'code'."
        )
        user_payload = {
            "attempt": attempt,
            "current_code": current_code,
            "failure_diff": diff_report,
            "transitions": transitions,
        }
        request = LLMRequest(
            role="patcher",
            system_prompt=system_prompt,
            user_prompt=json.dumps(user_payload, ensure_ascii=False),
            response_format="json",
            metadata={"run_id": run_id, "attempt": attempt, "mode": "patch"},
        )
        response = await self.router.complete(request)
        guardrails.check_and_record_cost(run_id, response.cost_usd)

        if response.provider == "mock" and response.model == "mock-deterministic-v1":
            return _mock_patch_code(transitions)
        return _extract_code_from_response(response.text)

    async def propose_mdl_refactor(
        self,
        current_code: str,
        transitions: list[dict[str, Any]],
        *,
        run_id: str,
        guardrails: GuardrailEngine,
    ) -> str:
        system_prompt = (
            "Compress the verified Python world model into shorter, cleaner general rules "
            "without changing behavior on any transition. Zero imports. Return JSON key 'code'."
        )
        user_payload = {
            "current_code": current_code,
            "transition_count": len(transitions),
        }
        request = LLMRequest(
            role="patcher",
            system_prompt=system_prompt,
            user_prompt=json.dumps(user_payload, ensure_ascii=False),
            response_format="json",
            metadata={"run_id": run_id, "mode": "mdl_refactor"},
        )
        response = await self.router.complete(request)
        guardrails.check_and_record_cost(run_id, response.cost_usd)

        if response.provider == "mock" and response.model == "mock-deterministic-v1":
            return _MOCK_MDL_COMPACT_MODEL
        return _extract_code_from_response(response.text)