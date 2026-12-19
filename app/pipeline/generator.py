"""Divergent generator producing 10 candidates (3 conv, 3 low-cost, 2 auto, 2 unconv)."""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from app.core.guardrails import GuardrailEngine
from app.core.llm_router import LLMRequest, LLMRouter, ProviderCallError
from app.pipeline.extractor import ExtractedConstraints
from app.schemas import SolutionCandidate, SolutionCategory

REQUIRED_CATEGORY_QUOTA: dict[SolutionCategory, int] = {
    "conventional": 3,
    "low_cost": 3,
    "automated": 2,
    "unconventional": 2,
}
TOTAL_CANDIDATES = sum(REQUIRED_CATEGORY_QUOTA.values())

_SUMMARY_FALLBACK_KEYS = (
    "summary",
    "description",
    "rationale",
    "overview",
    "details",
    "approach",
    "title",
)
_EXPERIMENT_FALLBACK_KEYS = (
    "first_experiment",
    "experiment",
    "first_step",
    "validation_step",
    "next_step",
    "pilot",
    "action",
)
_ASSUMPTION_FALLBACK_KEYS = ("assumptions", "constraints", "prerequisites")
_TRADEOFF_FALLBACK_KEYS = ("trade_offs", "tradeoffs", "risks", "limitations", "cons")


@dataclass(frozen=True)
class GenerationBatch:
    """Output of Generator, keeping internal CoT strictly separated from candidate data."""

    candidates: list[SolutionCandidate]
    generator_cot: str  # Never passed to the isolated Judge
    cost_usd: Decimal = Decimal("0.00")
    metadata: dict[str, str] = field(default_factory=dict)


def validate_candidate_batch(candidates: list[SolutionCandidate]) -> None:
    """Enforce exactly 10 candidates with the strict 3+3+2+2 category distribution."""
    if len(candidates) != TOTAL_CANDIDATES:
        raise ValueError(f"Expected {TOTAL_CANDIDATES} candidates, got {len(candidates)}.")
    counts = Counter(c.category for c in candidates)
    for category, expected in REQUIRED_CATEGORY_QUOTA.items():
        actual = counts.get(category, 0)
        if actual != expected:
            raise ValueError(
                f"Category '{category}' requires {expected} candidates, got {actual}."
            )


def _rebalance_categories_if_needed(
    candidates: list[SolutionCandidate],
) -> list[SolutionCandidate]:
    """Rebalance category counts only when batch size is 10 so minor drift does not fail."""
    if len(candidates) != TOTAL_CANDIDATES:
        return candidates

    counts = Counter(c.category for c in candidates)
    if all(counts.get(cat, 0) == expected for cat, expected in REQUIRED_CATEGORY_QUOTA.items()):
        return candidates

    deficits: list[SolutionCategory] = []
    for cat, expected in REQUIRED_CATEGORY_QUOTA.items():
        shortfall = expected - counts.get(cat, 0)
        if shortfall > 0:
            deficits.extend([cat] * shortfall)

    if not deficits:
        return candidates

    deficit_idx = 0
    seen_surplus: Counter[SolutionCategory] = Counter()
    rebalanced: list[SolutionCandidate] = []

    for cand in candidates:
        expected = REQUIRED_CATEGORY_QUOTA[cand.category]
        seen_surplus[cand.category] += 1
        if seen_surplus[cand.category] > expected and deficit_idx < len(deficits):
            new_category = deficits[deficit_idx]
            deficit_idx += 1
            rebalanced.append(cand.model_copy(update={"category": new_category}))
        else:
            rebalanced.append(cand)

    return rebalanced


def _strip_json_fences(raw_text: str) -> str:
    """Strip optional Markdown code fences around JSON payloads."""
    text = raw_text.strip()
    match = re.match(r"^```(?:json)?\s*([\s\S]*?)\s*```$", text, flags=re.IGNORECASE)
    return match.group(1).strip() if match else text


def _first_non_empty_str(mapping: dict[str, Any], keys: tuple[str, ...]) -> str | None:
    for key in keys:
        value = mapping.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _normalize_str_list(mapping: dict[str, Any], keys: tuple[str, ...]) -> list[str]:
    for key in keys:
        value = mapping.get(key)
        if isinstance(value, list):
            cleaned = [str(v).strip() for v in value if v is not None and str(v).strip()]
            if cleaned:
                return cleaned[:4]
        elif isinstance(value, str) and value.strip():
            return [value.strip()]
    return []


def _canonical_candidate_id(
    raw_id: Any,
    category: Any,
    index: int,
    seen_ids: set[str],
) -> str:
    """Produce a stable, unique ID across retries so best_seen deduplication stays consistent."""
    raw_str = str(raw_id).strip() if raw_id not in (None, "") else ""
    category_prefix = (
        str(category).strip().lower()
        if isinstance(category, str) and category.strip()
        else "cand"
    )
    is_generic_id = (
        not raw_str
        or raw_str.isdigit()
        or bool(re.fullmatch(r"c(?:and)?[_-]?\d+", raw_str, flags=re.IGNORECASE))
    )
    candidate_id = f"{category_prefix}-{index + 1}" if is_generic_id else raw_str

    if candidate_id not in seen_ids:
        seen_ids.add(candidate_id)
        return candidate_id

    suffix = 2
    while f"{candidate_id}-{suffix}" in seen_ids:
        suffix += 1
    unique_id = f"{candidate_id}-{suffix}"
    seen_ids.add(unique_id)
    return unique_id


def _normalize_candidate(
    raw: Any,
    index: int,
    *,
    seen_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Normalize Gemini candidate dicts before SolutionCandidate validation."""
    if not isinstance(raw, dict):
        raise TypeError(f"Candidate at index {index} must be an object.")

    item = dict(raw)
    tracked_ids = seen_ids if seen_ids is not None else set()

    item["id"] = _canonical_candidate_id(
        item.get("id"),
        item.get("category"),
        index,
        tracked_ids,
    )

    if not isinstance(item.get("summary"), str) or not item["summary"].strip():
        fallback_summary = _first_non_empty_str(item, _SUMMARY_FALLBACK_KEYS)
        if fallback_summary:
            item["summary"] = fallback_summary

    if not isinstance(item.get("first_experiment"), str) or not item["first_experiment"].strip():
        fallback_exp = _first_non_empty_str(item, _EXPERIMENT_FALLBACK_KEYS)
        if fallback_exp:
            item["first_experiment"] = fallback_exp
        else:
            title_or_id = (
                item.get("title").strip()
                if isinstance(item.get("title"), str) and item["title"].strip()
                else item["id"]
            )
            item["first_experiment"] = f"Run a scoped pilot to validate {title_or_id}."

    item["assumptions"] = _normalize_str_list(item, _ASSUMPTION_FALLBACK_KEYS)
    item["trade_offs"] = _normalize_str_list(item, _TRADEOFF_FALLBACK_KEYS)

    return item


def _build_mock_candidates(
    constraints: ExtractedConstraints,
    attempt: int,
    rejection_feedback: list[str],
) -> list[SolutionCandidate]:
    """Generate 10 structured, domain-aware candidates deterministically for mock mode."""
    prefix = f"a{attempt}"
    budget_note = f"within USD {constraints.budget_usd:.2f}"
    limit_note = (
        constraints.technical_limits[0]
        if constraints.technical_limits
        else "standard local tooling"
    )
    feedback_suffix = (
        f" (revised after {len(rejection_feedback)} critique note(s))"
        if rejection_feedback
        else ""
    )

    specs: list[tuple[str, SolutionCategory, str, str, str]] = [
        # 3 conventional
        (
            f"{prefix}-conv-1",
            "conventional",
            f"Phased {constraints.domain} Baseline Audit",
            (
                f"Audit existing bottlenecks first and execute top 3 quick wins "
                f"{budget_note} with rollback checkpoints and blast-radius caps{feedback_suffix}."
            ),
            f"Run a 48-hour baseline measurement covering {constraints.objective[:80]}.",
        ),
        (
            f"{prefix}-conv-2",
            "conventional",
            f"Standard Operating Checklist for {constraints.domain}",
            (
                f"Formalize repeatable SOPs with explicit owners, rollback steps, and "
                f"{constraints.timeline} milestones{feedback_suffix}."
            ),
            "Pilot the checklist on one live workflow for 3 days.",
        ),
        (
            f"{prefix}-conv-3",
            "conventional",
            "Vendor & Resource Re-Allocation Plan",
            (
                f"Renegotiate or drop underused services to free headroom "
                f"{budget_note} with reversible contract clauses{feedback_suffix}."
            ),
            "Rank top 5 recurring expenses by utilization ratio.",
        ),
        # 3 low_cost
        (
            f"{prefix}-low-1",
            "low_cost",
            "Open-Source Drop-In Replacement Sprint",
            (
                f"Swap paid utilities for lean open-source equivalents respecting "
                f"{limit_note}{feedback_suffix}."
            ),
            "Benchmark one open-source replacement in an isolated staging run.",
        ),
        (
            f"{prefix}-low-2",
            "low_cost",
            "Pareto 20% Scope Trim",
            (
                f"Eliminate the lowest-value 20% of workload before spending more "
                f"{budget_note}{feedback_suffix}."
            ),
            "Tag last week's tasks by measurable impact and pause the bottom tier.",
        ),
        (
            f"{prefix}-low-3",
            "low_cost",
            "Manual Concierge Validation First",
            (
                f"Test the proposed fix manually on a small cohort before engineering "
                f"anything{feedback_suffix}."
            ),
            "Execute 5 manual end-to-end runs and record time/cost delta.",
        ),
        # 2 automated
        (
            f"{prefix}-auto-1",
            "automated",
            "Scheduled Threshold Alerting & Guardrail Script",
            (
                f"Deploy lightweight scheduled checks respecting {limit_note} with "
                f"dry-run gating and instant rollback to prevent regressions{feedback_suffix}."
            ),
            "Schedule one read-only dry-run alert script and inspect false positives.",
        ),
        (
            f"{prefix}-auto-2",
            "automated",
            "Rule-Based Pipeline Automation with HITL Gate",
            (
                f"Automate repetitive steps behind canary blast-radius limits, reversible "
                f"state snapshots, and human approval on irreversible actions{feedback_suffix}."
            ),
            "Automate step 1 in dry-run mode and verify approval payload output.",
        ),
        # 2 unconventional
        (
            f"{prefix}-unconv-1",
            "unconventional",
            "Constraint-Inversion Experiment",
            (
                f"Invert the primary assumption to test whether zero-spend redesign hits "
                f"{constraints.objective[:60]}{feedback_suffix}."
            ),
            "Draft a 1-page inversion test and validate with one stakeholder.",
        ),
        (
            f"{prefix}-unconv-2",
            "unconventional",
            "Cross-Domain Pattern Transfer Play",
            (
                f"Borrow an established control loop from adjacent operations to stabilize "
                f"{constraints.domain}{feedback_suffix}."
            ),
            "Map one analogous control loop to current metrics and run a 2-day probe.",
        ),
    ]

    return [
        SolutionCandidate(
            id=cid,
            title=title,
            category=cat,
            summary=summary,
            assumptions=[
                f"Operates within {constraints.geography} context.",
                f"Hard constraint respected: {limit_note}.",
            ],
            trade_offs=[
                f"Scoped to fit {constraints.timeline}.",
                "Initial measurement required before full rollout.",
            ],
            first_experiment=experiment,
        )
        for cid, cat, title, summary, experiment in specs
    ]


class DivergentGenerator:
    """Produces 10 structured candidate solutions with strict 3+3+2+2 distribution."""

    def __init__(self, router: LLMRouter) -> None:
        self.router = router

    async def generate(
        self,
        constraints: ExtractedConstraints,
        *,
        run_id: str,
        guardrails: GuardrailEngine,
        attempt: int = 1,
        rejection_feedback: list[str] | None = None,
    ) -> GenerationBatch:
        feedback = rejection_feedback or []
        safeguard_directives = [
            (
                "Every 'conventional' and 'automated' candidate MUST include an explicit "
                "rollback mechanism and blast-radius limit (e.g., phased canary, dry-run gate, "
                "or reversible snapshot) inside 'summary', 'trade_offs', or 'first_experiment'."
            ),
            (
                "Keep 'real_world_risk' low by preferring reversible, scoped pilots over "
                "destructive bulk changes."
            ),
        ]
        merged_feedback = [*feedback, *safeguard_directives] if attempt > 1 else feedback

        system_prompt = (
            "Generate exactly 10 distinct solution candidates as compact JSON with keys "
            "'generator_cot' (1-2 sentences max) and 'candidates'. Required category counts: "
            "3 conventional, 3 low_cost, 2 automated, 2 unconventional. "
            "Each candidate MUST include string 'id', 'title', 'category', 'summary' "
            "(1-2 sentences), string list 'assumptions' (1-2 items), string list 'trade_offs' "
            "(1-2 items), and string 'first_experiment' (1 sentence). "
            "For 'conventional' and 'automated' candidates, explicitly state rollback and "
            "blast-radius safeguards (canary scope, dry-run mode, or reversible backup) "
            "so real-world risk stays low while maintaining high feasibility and speed."
        )
        user_payload = {
            "attempt": attempt,
            "constraints": constraints.model_dump(),
            "prior_rejection_feedback": merged_feedback,
        }
        request = LLMRequest(
            role="generator",
            system_prompt=system_prompt,
            user_prompt=json.dumps(user_payload, ensure_ascii=False),
            response_format="json",
            max_tokens=8192,
            metadata={"run_id": run_id, "attempt": attempt},
        )

        response = await self.router.complete(request)
        guardrails.check_and_record_cost(run_id, response.cost_usd)

        if response.provider == "mock" and response.model == "mock-deterministic-v1":
            candidates = _build_mock_candidates(constraints, attempt, merged_feedback)
            cot = (
                f"INTERNAL_GENERATOR_COT attempt={attempt} "
                f"domain={constraints.domain} budget={constraints.budget_usd}"
            )
            validate_candidate_batch(candidates)
            return GenerationBatch(
                candidates=candidates,
                generator_cot=cot,
                cost_usd=response.cost_usd,
                metadata={"provider": response.provider, "model": response.model},
            )

        try:
            parsed = json.loads(_strip_json_fences(response.text))
            if not isinstance(parsed, dict):
                raise TypeError("Generator response must be a JSON object.")
            raw_candidates = parsed["candidates"]
            if not isinstance(raw_candidates, list):
                raise TypeError("'candidates' must be a list.")
            cot = str(parsed.get("generator_cot", ""))
            seen_ids: set[str] = set()
            normalized = [
                _normalize_candidate(item, idx, seen_ids=seen_ids)
                for idx, item in enumerate(raw_candidates)
            ]
            candidates = [SolutionCandidate.model_validate(item) for item in normalized]
            candidates = _rebalance_categories_if_needed(candidates)
            validate_candidate_batch(candidates)
        except Exception as exc:
            raise ProviderCallError(
                f"Generator returned invalid 10-candidate payload: {exc}"
            ) from exc

        return GenerationBatch(
            candidates=candidates,
            generator_cot=cot,
            cost_usd=response.cost_usd,
            metadata={"provider": response.provider, "model": response.model},
        )