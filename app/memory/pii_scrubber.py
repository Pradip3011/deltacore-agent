"""Scrubs emails, API keys, JWTs, PAN, Aadhaar, and SSNs before DB writes."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

_SCRUB_PATTERNS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "jwt",
        re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b"),
        "[REDACTED_JWT]",
    ),
    (
        "api_key",
        re.compile(r"\bAIza[0-9A-Za-z_-]{25,}\b"),
        "[REDACTED_API_KEY]",
    ),
    (
        "api_key",
        re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"),
        "[REDACTED_API_KEY]",
    ),
    (
        "api_key",
        re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b"),
        "[REDACTED_API_KEY]",
    ),
    (
        "api_key",
        re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
        "[REDACTED_API_KEY]",
    ),
    (
        "api_key",
        re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/-]{20,}=*"),
        "Bearer [REDACTED_API_KEY]",
    ),
    (
        "api_key",
        re.compile(
            r"(?i)\b(api[_-]?key|client[_-]?secret|password|access[_-]?token)"
            r"(\s*[:=]\s*['\"]?)([A-Za-z0-9._/+=-]{12,})(['\"]?)"
        ),
        r"\1\2[REDACTED_API_KEY]\4",
    ),
    (
        "email",
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
        "[REDACTED_EMAIL]",
    ),
    (
        "pan",
        re.compile(r"(?<![A-Za-z0-9])[A-Z]{5}[0-9]{4}[A-Z](?![A-Za-z0-9])"),
        "[REDACTED_PAN]",
    ),
    (
        "ssn",
        re.compile(r"(?<![A-Za-z0-9])(?!000|666|9\d\d)\d{3}-\d{2}-\d{4}(?![A-Za-z0-9])"),
        "[REDACTED_SSN]",
    ),
    (
        "aadhaar",
        re.compile(r"(?<![A-Za-z0-9])[2-9]\d{3}[\s-]?\d{4}[\s-]?\d{4}(?![A-Za-z0-9])"),
        "[REDACTED_AADHAAR]",
    ),
)


@dataclass(frozen=True)
class ScrubResult:
    """Scrubbed output along with per-category redaction counts."""

    value: Any
    redaction_counts: dict[str, int]

    @property
    def total_redactions(self) -> int:
        return sum(self.redaction_counts.values())


class PIIScrubber:
    """Deterministic regex scrubber applied to all persisted memory and audit payloads."""

    def __init__(
        self,
        patterns: tuple[tuple[str, re.Pattern[str], str], ...] = _SCRUB_PATTERNS,
    ) -> None:
        self._patterns = patterns

    def scrub_text(self, text: str) -> ScrubResult:
        counts: dict[str, int] = {}
        cleaned = text
        for category, pattern, replacement in self._patterns:
            cleaned, n = pattern.subn(replacement, cleaned)
            if n:
                counts[category] = counts.get(category, 0) + n
        return ScrubResult(value=cleaned, redaction_counts=counts)

    def scrub_value(self, value: Any) -> ScrubResult:
        counts: dict[str, int] = {}

        def _walk(item: Any) -> Any:
            if isinstance(item, str):
                result = self.scrub_text(item)
                for key, cnt in result.redaction_counts.items():
                    counts[key] = counts.get(key, 0) + cnt
                return result.value
            if isinstance(item, dict):
                return {
                    _walk(str(k)) if isinstance(k, str) else k: _walk(v)
                    for k, v in item.items()
                }
            if isinstance(item, list):
                return [_walk(v) for v in item]
            if isinstance(item, tuple):
                return tuple(_walk(v) for v in item)
            return item

        cleaned = _walk(value)
        return ScrubResult(value=cleaned, redaction_counts=counts)


DEFAULT_SCRUBBER = PIIScrubber()