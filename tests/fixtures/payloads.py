"""Synthetic valid/invalid payloads, fake PII/keys, and seeded grid configs."""

from __future__ import annotations

from typing import Any

VALID_ADVISORY_PAYLOAD: dict[str, Any] = {
    "domain": "Operations",
    "objective": "Reduce monthly cloud infrastructure costs by 30 percent.",
    "budget": 500.0,
    "timeline": "30 days",
    "geography": "India",
    "technical_limits": ["8GB RAM local dev machine", "No production downtime"],
}

INVALID_ADVISORY_PAYLOADS: tuple[dict[str, Any], ...] = (
    {
        "domain": "Operations",
        "objective": "   ",
        "budget": -100.0,
        "timeline": "30 days",
    },
    {
        "objective": "Automate regression QA",
        "budget": 250.0,
    },
    {
        **VALID_ADVISORY_PAYLOAD,
        "technical_limits": ["valid limit", "   "],
    },
)

SYNTHETIC_PII_SAMPLE: dict[str, Any] = {
    "email": "alice@example.com",
    "pan": "ABCDE1234F",
    "aadhaar": "2345 6789 0123",
    "ssn": "123-45-6789",
    "gemini_key": "AIzaSyDummyKeyValue123456789012345",
    "openai_key": "sk-test1234567890abcdef",
    "jwt": (
        "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0."
        "dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U"
    ),
}

SEEDED_GRID_CONFIGS: tuple[dict[str, Any], ...] = (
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

SAMPLE_MCP_CONFIG: dict[str, Any] = {
    "servers": [
        {
            "name": "fact-checker",
            "endpoint": "mock://fact-checker",
            "enabled": True,
            "timeout_sec": 0.5,
            "allowed_modes": ["read", "verify"],
            "tools": [
                {
                    "name": "check_pricing",
                    "description": "Verify cloud service pricing claims.",
                    "mode": "verify",
                    "read_only": True,
                }
            ],
        },
        {
            "name": "disabled-server",
            "endpoint": "mock://disabled",
            "enabled": False,
            "timeout_sec": 0.5,
            "allowed_modes": ["verify"],
            "tools": [
                {
                    "name": "hidden_tool",
                    "description": "Must stay undiscovered while server is disabled.",
                    "mode": "verify",
                    "read_only": True,
                }
            ],
        },
        {
            "name": "restricted-ops",
            "endpoint": "mock://ops",
            "enabled": True,
            "timeout_sec": 0.5,
            "allowed_modes": ["read"],
            "tools": [
                {
                    "name": "delete_cluster",
                    "description": "Write tool blocked by allowed_modes.",
                    "mode": "write",
                    "read_only": False,
                }
            ],
        },
    ]
}