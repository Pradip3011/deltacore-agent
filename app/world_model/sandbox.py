"""Isolated subprocess runner with AST validation, restricted builtins, and timeouts."""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from typing import Any

REQUIRED_FUNCTIONS = ("predict_next_state", "is_goal_reached")

BLOCKED_NAMES = frozenset(
    {
        "__import__",
        "breakpoint",
        "compile",
        "delattr",
        "eval",
        "exec",
        "getattr",
        "globals",
        "input",
        "locals",
        "memoryview",
        "object",
        "open",
        "setattr",
        "super",
        "type",
        "vars",
    }
)

_RUNNER_SCRIPT = r"""
import copy
import json
import sys

SAFE_BUILTINS = {
    "KeyError": KeyError,
    "TypeError": TypeError,
    "ValueError": ValueError,
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "enumerate": enumerate,
    "float": float,
    "int": int,
    "isinstance": isinstance,
    "len": len,
    "list": list,
    "max": max,
    "min": min,
    "range": range,
    "round": round,
    "set": set,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
}

payload = json.loads(sys.stdin.read())
code = payload["code"]
mode = payload["mode"]

namespace = {"__builtins__": SAFE_BUILTINS}
exec(compile(code, "<world_model>", "exec"), namespace)

predict_fn = namespace.get("predict_next_state")
goal_fn = namespace.get("is_goal_reached")
if not callable(predict_fn) or not callable(goal_fn):
    print(json.dumps({"ok": False, "error": "Missing required world model functions."}))
    sys.exit(0)

if mode == "predict":
    state_copy = copy.deepcopy(payload["state"])
    predicted = predict_fn(state_copy, payload["action"])
    goal = bool(goal_fn(copy.deepcopy(predicted)))
    print(json.dumps({"ok": True, "predicted_state": predicted, "goal_reached": goal}))
elif mode == "verify":
    transitions = payload["transitions"]
    for idx, item in enumerate(transitions):
        state_copy = copy.deepcopy(item["state"])
        predicted = predict_fn(state_copy, item["action"])
        expected = item["next_state"]
        if predicted != expected:
            diff = (
                f"Transition {idx} failed. "
                f"Action={item['action']}, Expected={expected}, Got={predicted}"
            )
            print(
                json.dumps(
                    {
                        "ok": True,
                        "passed": False,
                        "passed_count": idx,
                        "total_count": len(transitions),
                        "first_failure_diff": diff,
                    }
                )
            )
            sys.exit(0)
    print(
        json.dumps(
            {
                "ok": True,
                "passed": True,
                "passed_count": len(transitions),
                "total_count": len(transitions),
                "first_failure_diff": "",
            }
        )
    )
else:
    print(json.dumps({"ok": False, "error": f"Unknown sandbox mode: {mode}"}))
"""


class SandboxSecurityError(ValueError):
    """Raised when candidate world model code fails static AST safety checks."""


@dataclass(frozen=True)
class SandboxResult:
    """Normalized output returned from an isolated subprocess invocation."""

    ok: bool
    data: dict[str, Any]
    error: str = ""
    timed_out: bool = False


def validate_model_ast(code: str) -> None:
    """Reject unsafe imports, dunder access, blocked builtins, or missing contracts."""
    if not code.strip():
        raise SandboxSecurityError("Candidate world model code cannot be empty.")

    try:
        tree = ast.parse(code, filename="candidate_world_model.py")
    except SyntaxError as exc:
        raise SandboxSecurityError(f"Syntax error in candidate model: {exc.msg}") from exc

    defined_funcs = {
        node.name for node in tree.body if isinstance(node, ast.FunctionDef)
    }
    for func_name in REQUIRED_FUNCTIONS:
        if func_name not in defined_funcs:
            raise SandboxSecurityError(f"Candidate model must define '{func_name}'.")

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            raise SandboxSecurityError("Imports are disallowed inside world models.")
        if isinstance(node, ast.ImportFrom):
            allowed_future = (
                node.level == 0
                and node.module == "__future__"
                and all(alias.name == "annotations" for alias in node.names)
            )
            if not allowed_future:
                raise SandboxSecurityError("Imports are disallowed inside world models.")
        if isinstance(
            node,
            (
                ast.AsyncFunctionDef,
                ast.Await,
                ast.Yield,
                ast.YieldFrom,
                ast.Global,
                ast.Nonlocal,
            ),
        ):
            raise SandboxSecurityError(
                f"Construct '{type(node).__name__}' is disallowed inside world models."
            )
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise SandboxSecurityError(f"Private/dunder attribute '{node.attr}' is disallowed.")
        if isinstance(node, ast.Name) and (
            node.id in BLOCKED_NAMES or node.id.startswith("__")
        ):
            raise SandboxSecurityError(
                f"Identifier '{node.id}' is disallowed inside world models."
            )


def _minimal_subprocess_env() -> dict[str, str]:
    """Build a secret-free environment suitable for Windows and POSIX Python subprocesses."""
    env: dict[str, str] = {
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
    }
    if os.name == "nt":
        for key in ("SYSTEMROOT", "WINDIR"):
            if key in os.environ:
                env[key] = os.environ[key]
    return env


def run_in_sandbox(
    code: str,
    payload: dict[str, Any],
    *,
    timeout_sec: float = 3.0,
) -> SandboxResult:
    """Validate AST and execute payload in an isolated Python subprocess."""
    try:
        validate_model_ast(code)
    except SandboxSecurityError as exc:
        return SandboxResult(ok=False, data={}, error=str(exc))

    envelope = {"code": code, **payload}
    with tempfile.TemporaryDirectory(prefix="deltacore_sbx_") as tmpdir:
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", _RUNNER_SCRIPT],
                input=json.dumps(envelope),
                text=True,
                capture_output=True,
                cwd=tmpdir,
                env=_minimal_subprocess_env(),
                timeout=timeout_sec,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return SandboxResult(
                ok=False,
                data={},
                error=f"Sandbox timeout after {timeout_sec:.1f}s (possible infinite loop).",
                timed_out=True,
            )

    if proc.returncode != 0:
        stderr = proc.stderr.strip().splitlines()
        summary = stderr[-1] if stderr else f"Exit code {proc.returncode}"
        return SandboxResult(ok=False, data={}, error=f"Sandbox runtime error: {summary}")

    try:
        data = json.loads(proc.stdout.strip())
    except json.JSONDecodeError:
        return SandboxResult(ok=False, data={}, error="Sandbox returned invalid JSON output.")

    if not data.get("ok"):
        return SandboxResult(ok=False, data=data, error=str(data.get("error", "Sandbox failure.")))

    return SandboxResult(ok=True, data=data)