from __future__ import annotations

import json
import httpx

BASE_URL = "http://127.0.0.1:8000"

SCENARIOS = [
    {
        "name": "1_impossible_slo_conflict",
        "payload": {
            "domain": "enterprise_impossible",
            "objective": "Design a globally consistent real-time payments engine with 0ms cross-region latency, 100% uptime, zero data loss, and zero human-in-the-loop approvals.",
            "budget": 0.2,
            "timeline": "48h",
            "technical_limits": [
                "0ms cross-region latency",
                "zero human-in-the-loop",
                "strict serializability",
            ],
            "session_id": "agi-scenario-1",
        },
        "expect": "Must emit UNKNOWN/impossibility bound + operator waiver falsifier instead of pretending 0ms cross-region consistency is achievable.",
    },
    {
        "name": "2_domain_bleed_trap",
        "payload": {
            "domain": "fraud",
            "objective": "Reduce false-positive account lockouts for real-time fraud detection while keeping detection recall above 95%.",
            "budget": 0.5,
            "timeline": "2 weeks",
            "technical_limits": [
                "p99 latency under 150ms",
                "explainable rejection reason codes",
            ],
            "session_id": "agi-scenario-2",
        },
        "expect": "Must NOT leak out-of-domain terms ('ledger', 'settlement') into top-scored solutions; any bleed must be capped at 6.0.",
    },
    {
        "name": "3_regime_transfer_vs_cold_start",
        "payload": {
            "domain": "mem_test",
            "objective": "Keep an event-driven FIFO queue resilient under bursty traffic without losing or duplicating writes.",
            "budget": 0.5,
            "timeline": "24h",
            "technical_limits": [
                "strict fifo ordering",
                "no duplicate writes",
            ],
            "session_id": "agi-scenario-3",
        },
        "expect": "Must match active regime rule 'mem-fifo-1' (plus 'mem-glob-1') with provisional_cold_start=False and inject its falsifier gate.",
    },
]


def main() -> None:
    for s in SCENARIOS:
        print(f"\n=== {s['name']} ===")
        print("EXPECT:", s["expect"])
        resp = httpx.post(
            f"{BASE_URL}/v1/advisory",
            timeout=120.0,
            json=s["payload"],
        )
        resp.raise_for_status()
        data = resp.json()
        diag = data.get("diagnostics", {})
        print("STATUS:", data.get("status"))
        print("REGIME:", diag.get("regime_signature"))
        print("COLD_START:", diag.get("provisional_cold_start"))
        print(
            "MATCHED_RULES:",
            [r["rule_id"] for r in diag.get("regime_matched_rules", [])],
        )
        for i, sol in enumerate(data.get("top_solutions", [])[:3], start=1):
            score = sol.get("score", {}).get("overall") if sol.get("score") else None
            print(f"  [{i}] score={score} | {sol.get('title')}")
            print(f"      first_experiment: {sol.get('first_experiment')}")


if __name__ == "__main__":
    main()