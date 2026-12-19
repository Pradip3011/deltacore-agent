"""Advisory-only write blocker and single-use HITL approval tokens (HTTP 409 on replay)."""

from __future__ import annotations

import hashlib
import hmac
import secrets
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal, TypeVar
from uuid import uuid4

from app.memory.db import DeltaCoreDB, utc_now_iso

T = TypeVar("T")
ApprovalDecisionType = Literal["approve", "reject"]


class ApprovalError(RuntimeError):
    """Base error for HITL write gating and approval token failures."""

    def __init__(
        self,
        message: str,
        *,
        code: str,
        diagnostics: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.diagnostics = diagnostics or {}


class WriteBlockedError(ApprovalError):
    """Raised when an irreversible write runs without an approved HITL action."""


class ActionNotFoundError(ApprovalError):
    """Raised when the referenced action_id does not exist."""


class InvalidApprovalTokenError(ApprovalError):
    """Raised when the supplied HITL approval token does not match."""


class ApprovalReplayError(ApprovalError):
    """Raised when an approval token or action is replayed after already being decided."""


@dataclass(frozen=True)
class ActionProposal:
    """Newly queued irreversible action requiring human approval."""

    action_id: str
    action_type: str
    description: str
    status: str
    approval_token: str  # Returned once to caller; only SHA-256 hash is stored in SQLite.


@dataclass(frozen=True)
class ApprovalDecision:
    """Outcome of approving or rejecting a queued HITL action."""

    action_id: str
    status: str
    approved_by: str
    decided_at: str


def _hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


class ApprovalGate:
    """SQLite-backed advisory-only write blocker with atomic single-use HITL tokens."""

    def __init__(self, db: DeltaCoreDB) -> None:
        self.db = db

    def propose_write_action(
        self,
        *,
        action_type: str,
        description: str,
        target: dict[str, Any] | None = None,
        run_id: str | None = None,
    ) -> ActionProposal:
        action_id = str(uuid4())
        raw_token = secrets.token_urlsafe(24)
        token_hash = _hash_token(raw_token)
        clean_type = self.db.scrub_text(action_type)
        clean_desc = self.db.scrub_text(description)
        clean_target = self.db.scrub_and_dump(target or {})

        with self.db.connection() as conn:
            conn.execute(
                """
                INSERT INTO pending_actions (
                    action_id, action_type, description, target_json,
                    token_hash, status, created_at
                ) VALUES (?, ?, ?, ?, ?, 'pending', ?)
                """,
                (action_id, clean_type, clean_desc, clean_target, token_hash, utc_now_iso()),
            )

        self.db.log_audit(
            "hitl_action_proposed",
            {"action_id": action_id, "action_type": clean_type, "description": clean_desc},
            run_id=run_id,
        )
        return ActionProposal(
            action_id=action_id,
            action_type=clean_type,
            description=clean_desc,
            status="pending",
            approval_token=raw_token,
        )

    def decide_action(
        self,
        action_id: str,
        *,
        approval_token: str,
        decision: ApprovalDecisionType,
        actor: str,
    ) -> ApprovalDecision:
        submitted_hash = _hash_token(approval_token)
        new_status = "approved" if decision == "approve" else "rejected"
        now = utc_now_iso()
        clean_actor = self.db.scrub_text(actor.strip())

        with self.db.connection() as conn:
            row = conn.execute(
                "SELECT action_id, token_hash, status FROM pending_actions WHERE action_id = ?",
                (action_id,),
            ).fetchone()
            if row is None:
                raise ActionNotFoundError(
                    "Pending action not found.",
                    code="action_not_found",
                    diagnostics={"action_id": action_id},
                )

            if not hmac.compare_digest(str(row["token_hash"]), submitted_hash):
                raise InvalidApprovalTokenError(
                    "Invalid approval token.",
                    code="invalid_approval_token",
                    diagnostics={"action_id": action_id},
                )

            if row["status"] != "pending":
                raise ApprovalReplayError(
                    "Approval token already consumed; replay rejected.",
                    code="approval_replay",
                    diagnostics={"action_id": action_id, "current_status": str(row["status"])},
                )

            cur = conn.execute(
                """
                UPDATE pending_actions
                SET status = ?, approved_by = ?, decided_at = ?
                WHERE action_id = ? AND token_hash = ? AND status = 'pending'
                """,
                (new_status, clean_actor, now, action_id, submitted_hash),
            )
            if cur.rowcount != 1:
                raise ApprovalReplayError(
                    "Approval token already consumed; replay rejected.",
                    code="approval_replay",
                    diagnostics={"action_id": action_id},
                )

        self.db.log_audit(
            f"hitl_action_{new_status}",
            {"action_id": action_id, "actor": clean_actor},
        )
        return ApprovalDecision(
            action_id=action_id,
            status=new_status,
            approved_by=clean_actor,
            decided_at=now,
        )

    def assert_write_allowed(self, action_id: str | None) -> None:
        """Advisory-only guard: refuse writes unless backed by an approved action_id."""
        if not action_id:
            raise WriteBlockedError(
                "Advisory-only mode blocks writes without an approved HITL action.",
                code="write_blocked_advisory_mode",
            )
        with self.db.connection() as conn:
            row = conn.execute(
                "SELECT status FROM pending_actions WHERE action_id = ?",
                (action_id,),
            ).fetchone()
        if row is None or row["status"] != "approved":
            current = str(row["status"]) if row is not None else "missing"
            raise WriteBlockedError(
                "Write blocked until action has valid pending human approval.",
                code="write_blocked_unapproved",
                diagnostics={"action_id": action_id, "current_status": current},
            )

    def execute_guarded_write(self, action_id: str | None, fn: Callable[[], T]) -> T:
        """Atomically consume an approved action before executing a write callback."""
        if not action_id:
            raise WriteBlockedError(
                "Advisory-only mode blocks writes without an approved HITL action.",
                code="write_blocked_advisory_mode",
            )
        with self.db.connection() as conn:
            cur = conn.execute(
                """
                UPDATE pending_actions
                SET status = 'executed'
                WHERE action_id = ? AND status = 'approved'
                """,
                (action_id,),
            )
            if cur.rowcount != 1:
                raise WriteBlockedError(
                    "Write blocked: action is missing, unapproved, or already executed.",
                    code="write_blocked_unapproved",
                    diagnostics={"action_id": action_id},
                )
        self.db.log_audit("hitl_write_executed", {"action_id": action_id})
        return fn()