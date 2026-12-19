"""Live fact and sandbox verification with timeout penalties (no hallucination)."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from app.mcp.registry import MCPRegistry, MCPServerConfig, MCPToolSpec
from app.world_model.verifier import verify_model_code

VerificationStatus = Literal["verified", "unverified", "timeout", "unavailable", "error"]


@dataclass(frozen=True)
class VerificationOutcome:
    """Grounded verification result carrying an explicit penalty on unverified outcomes."""

    tool_name: str
    claim: str
    verified: bool
    status: VerificationStatus
    confidence_penalty: float
    latency_ms: float
    message: str
    evidence: dict[str, Any] = field(default_factory=dict)


class ToolInvoker(Protocol):
    """Protocol implemented by mock and live MCP transport clients."""

    async def invoke(
        self,
        server: MCPServerConfig,
        tool: MCPToolSpec,
        payload: dict[str, Any],
    ) -> dict[str, Any]: ...


class MockToolInvoker:
    """Deterministic zero-cost MCP invoker for local Phase 1 verification and tests."""

    def __init__(
        self,
        handlers: dict[str, Callable[[dict[str, Any]], Any]] | None = None,
        *,
        simulated_delay_sec: float = 0.0,
    ) -> None:
        self._handlers = handlers or {}
        self._simulated_delay_sec = simulated_delay_sec
        self.invocations: list[tuple[str, str, dict[str, Any]]] = []

    async def invoke(
        self,
        server: MCPServerConfig,
        tool: MCPToolSpec,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        self.invocations.append((server.name, tool.name, dict(payload)))
        if self._simulated_delay_sec > 0:
            await asyncio.sleep(self._simulated_delay_sec)
        handler = self._handlers.get(tool.name)
        if handler is None:
            return {"verified": False, "evidence": {}, "message": "No verification record found."}
        result = handler(payload)
        if asyncio.iscoroutine(result):
            result = await result
        return dict(result)


class LiveVerifierTool:
    """Verifies factual claims or candidate code via configured MCP tools with timeouts."""

    def __init__(
        self,
        registry: MCPRegistry,
        invoker: ToolInvoker,
        *,
        timeout_penalty: float = 0.35,
        unavailable_penalty: float = 0.40,
        unverified_penalty: float = 0.25,
    ) -> None:
        self.registry = registry
        self.invoker = invoker
        self.timeout_penalty = timeout_penalty
        self.unavailable_penalty = unavailable_penalty
        self.unverified_penalty = unverified_penalty

    async def verify_claim(
        self,
        tool_name: str,
        claim: str,
        *,
        payload: dict[str, Any] | None = None,
        timeout_override_sec: float | None = None,
    ) -> VerificationOutcome:
        """Verify a claim through a registered read/verify MCP tool without fabricating results."""
        started = time.perf_counter()
        resolved = self.registry.resolve_tool(tool_name)
        if resolved is None:
            return VerificationOutcome(
                tool_name=tool_name,
                claim=claim,
                verified=False,
                status="unavailable",
                confidence_penalty=self.unavailable_penalty,
                latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
                message=(
                    f"Tool '{tool_name}' is unavailable or disallowed; claim left unverified."
                ),
            )

        server, tool = resolved
        if tool.mode == "write":
            return VerificationOutcome(
                tool_name=tool_name,
                claim=claim,
                verified=False,
                status="unavailable",
                confidence_penalty=self.unavailable_penalty,
                latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
                message=f"Write tool '{tool_name}' cannot be used for advisory verification.",
            )

        timeout_sec = (
            timeout_override_sec if timeout_override_sec is not None else server.timeout_sec
        )
        request_payload = {"claim": claim, **(payload or {})}

        try:
            raw = await asyncio.wait_for(
                self.invoker.invoke(server, tool, request_payload),
                timeout=timeout_sec,
            )
        except TimeoutError:
            return VerificationOutcome(
                tool_name=tool_name,
                claim=claim,
                verified=False,
                status="timeout",
                confidence_penalty=self.timeout_penalty,
                latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
                message=(
                    f"Verification timed out after {timeout_sec:.2f}s; "
                    "confidence penalized and no fact assumed."
                ),
            )
        except Exception as exc: # noqa: BLE001
            return VerificationOutcome(
                tool_name=tool_name,
                claim=claim,
                verified=False,
                status="error",
                confidence_penalty=self.unavailable_penalty,
                latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
                message=f"Verification failed ({type(exc).__name__}); claim left unverified.",
            )

        is_verified = bool(raw.get("verified", False))
        evidence = raw.get("evidence", {})
        message = str(
            raw.get(
                "message",
                "Claim verified by MCP tool." if is_verified else "Claim could not be verified.",
            )
        )
        return VerificationOutcome(
            tool_name=tool_name,
            claim=claim,
            verified=is_verified,
            status="verified" if is_verified else "unverified",
            confidence_penalty=0.0 if is_verified else self.unverified_penalty,
            latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
            message=message,
            evidence=evidence if isinstance(evidence, dict) else {},
        )

    def verify_code_in_sandbox(
        self,
        code: str,
        transitions: list[dict[str, Any]],
        *,
        claim: str = "world_model_replay",
        timeout_sec: float = 3.0,
    ) -> VerificationOutcome:
        """Delegate executable verification to the isolated world model sandbox."""
        started = time.perf_counter()
        result = verify_model_code(code, transitions, timeout_sec=timeout_sec)
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        if result.passed:
            return VerificationOutcome(
                tool_name="ewm_sandbox",
                claim=claim,
                verified=True,
                status="verified",
                confidence_penalty=0.0,
                latency_ms=elapsed_ms,
                message=f"Verified {result.passed_count}/{result.total_count} transitions.",
                evidence={"passed_count": result.passed_count, "total_count": result.total_count},
            )
        status: VerificationStatus = "timeout" if result.timed_out else "unverified"
        penalty = self.timeout_penalty if result.timed_out else self.unverified_penalty
        return VerificationOutcome(
            tool_name="ewm_sandbox",
            claim=claim,
            verified=False,
            status=status,
            confidence_penalty=penalty,
            latency_ms=elapsed_ms,
            message=result.first_failure_diff or "Sandbox verification failed.",
            evidence={"passed_count": result.passed_count, "total_count": result.total_count},
        )

    @staticmethod
    def apply_penalty(base_score: float, outcome: VerificationOutcome) -> float:
        """Reduce a confidence or rubric score proportionally to the verification penalty."""
        clamped_penalty = max(0.0, min(1.0, outcome.confidence_penalty))
        return round(max(0.0, base_score * (1.0 - clamped_penalty)), 2)