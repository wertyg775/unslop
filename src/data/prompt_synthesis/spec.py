"""The prompt contract: styles, chunk positions, length caps and quality thresholds."""

from __future__ import annotations

import hashlib
import re
from typing import Any

STYLES: tuple[str, ...] = (
    "concise_brief",
    "rough_notes",
    "conversational_qa",
    "minimal_direct",
)

POSITIONS: tuple[str, ...] = ("whole", "opening", "middle", "ending")

MIN_SPECIFICS_RECALL = 0.80
MAX_SHARED_NGRAM = 5
RATIO_CAPS: dict[str, float] = {
    "rough_notes": 0.35,
    "minimal_direct": 0.45,
    "concise_brief": 0.45,
    "conversational_qa": 0.45,
}


# ---------------------------------------------------------------------------
# Basic deterministic helpers
# ---------------------------------------------------------------------------


def round_words(n: int) -> int:
    return max(200, int(round(n / 50.0) * 50))


def chunk_position(chunk: dict[str, Any]) -> str:
    """Return whole / opening / middle / ending from 1-indexed chunk_index and total_chunks."""
    ci = int(chunk["chunk_index"])
    tc = int(chunk["total_chunks"])
    if tc <= 1:
        return "whole"
    if ci <= 1:
        return "opening"
    if ci >= tc:
        return "ending"
    return "middle"


def assign_style(chunk_id: str) -> str:
    """Deterministically assign: 30% concise_brief, 30% rough_notes, 25% conversational_qa, 15% minimal_direct."""
    bucket = int(hashlib.md5(chunk_id.encode("utf-8")).hexdigest()[:8], 16) % 20
    if bucket < 6:
        return "concise_brief"
    if bucket < 12:
        return "rough_notes"
    if bucket < 17:
        return "conversational_qa"
    return "minimal_direct"


def ratio_cap_for_style(style: str) -> float:
    return RATIO_CAPS.get(style, 0.45)


def max_prompt_words_for_chunk(chunk_words: int, style: str) -> int:
    return int(chunk_words * ratio_cap_for_style(style))


def clean_prompt(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^(?:User\s*Prompt|Prompt)\s*:\s*", "", text, flags=re.I)
    if text.startswith('"') and text.endswith('"') and len(text) > 20:
        text = text[1:-1].strip()
    return text
