"""Batch prompt construction for the prompt-writing LLM, and stratified pilot-row selection."""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from typing import Any

from data.prompt_synthesis.spec import (
    assign_style,
    chunk_position,
    max_prompt_words_for_chunk,
    ratio_cap_for_style,
    round_words,
)

# ---------------------------------------------------------------------------
# Batch prompt construction for Gemini reverse-prompt synthesis
# ---------------------------------------------------------------------------

POSITION_INSTRUCTIONS: dict[str, str] = {
    "whole": "whole (standalone piece covering the full topic).",
    "opening": "opening (opening section of a longer piece — introduce the topic, no overall wrap-up).",
    "middle": (
        "middle (interior section of a longer piece — frame as 'the section on [topic]' of a longer "
        "piece, no intro and no wrap-up)."
    ),
    "ending": "ending (concluding section of a longer piece — bring the piece to a close, no general intro).",
}

STYLE_INSTRUCTIONS: str = (
    "Follow each item's exact `Style` AND its strict `Max prompt length`:\n"
    "- `rough_notes` (HARD CAP <= 35% of passage words): Genuinely terse, telegraphic fragments a user "
    "would jot down — NOT full sentences or long semicolon prose! Model after this density:\n"
    "  `Draft (~500w, section on X, no intro/wrap-up). Notes: FRE regex engine, agent-looped a month "
    "on rebar; overfit until holdout warning; AOT on separate thread; 2-4x long queries, ~7% holdout; "
    "mention you tested it against PCRE2.`\n"
    "- `minimal_direct` (HARD CAP <= 45% of passage words): 1-3 tight, dense plain-prose sentences "
    "(NO bullet list, NO preamble) giving the core claims, anecdotes, and concrete specifics.\n"
    "- `concise_brief` (HARD CAP <= 45% of passage words): 1 short framing sentence (topic, position, "
    "target words) + compact bullet points (`- ...`) stating claims and concrete specifics concisely "
    "(short bullets, NOT multi-sentence prose paragraphs).\n"
    "- `conversational_qa` (HARD CAP <= 45% of passage words): 1-2 tight plain-prose paragraphs "
    "(NO bullet list) asking for the piece and stating the key claims, anecdotes, and specifics — "
    "NEVER use I/me/my/myself (use 'Could you write...', 'Cover...', 'Mention that you...').\n"
)


def build_batch_prompt(
    batch: list[dict[str, Any]],
    feedback_by_id: dict[str, str] | None = None,
) -> str:
    """Build the workflow agent prompt for a batch of chunks."""
    is_retry = bool(feedback_by_id)
    header = (
        "Generate compact, neutral, content-complete user prompts for voice-SFT training.\n\n"
        "All passages are provided inline below. Do NOT read files, run commands, or call any "
        "tools other than `finish`. Immediately generate the prompt for EVERY chunk below and "
        "return them via `finish`.\n\n"
        "GOAL: The prompt supplies WHAT to say (claims + concrete specifics, NOT a sentence-by-sentence "
        "outline); the trained model supplies HOW to say it (structure, flow, and voice).\n\n"
        "PROMPT CONTRACT (ALL RULES ARE MANDATORY):\n"
        "1. COMPACT FULL COVERAGE (STRICT LENGTH CAP): Include EVERY concrete specific from the passage "
        "(people, companies, tools, numbers, percentages, dollar amounts, dates, versions, paths, flags, "
        "code identifiers, events, and anecdotes), PLUS the core claims — while DROPPING sentence-by-sentence "
        "restatement of the argument and paragraph flow. Respect each item's `Max prompt length` strictly "
        "(<= 35% of passage words for `rough_notes`; <= 45% for all other styles). Staying 10-20% under "
        "the word ceiling is ideal.\n"
        "2. NO FIRST PERSON & NO 'THE NARRATOR': Always refer to the writer as 'you'/'your' "
        "(e.g. 'mention that you spent 2-4 hours a day on the BBS at age 12', 'your family's $400,000 "
        "pledge'). NEVER write I, me, my, myself, I'm, I've, I'd, I'll, or 'the narrator' anywhere in "
        "the prompt (not even 'tell me' or 'explain to me').\n"
        "3. NEUTRAL PARAPHRASE (NO COPIED PHRASING): State claims and specifics plainly. NEVER reuse "
        "the author's phrasing, imagery, jokes, or any run of 6+ consecutive prose words (proper nouns, "
        "numbers, and code identifiers don't count toward the 6-word limit).\n"
        "4. ZERO STYLE INSTRUCTIONS & ZERO LEAKS:\n"
        "   - NEVER give tone/style/voice instructions (no 'witty', 'conversational', 'casual', "
        "'punchy', 'humorous', 'blog voice', 'informal', 'engaging', 'candid', etc.).\n"
        "   - NEVER mention any author's name, handle, or blog/site name (or URLs containing them). "
        "Refer to the author's own blog/newsletter/tweet generically ('your newsletter', 'a tweet').\n"
        "   - NEVER say 'rewrite this passage', 'rephrase this excerpt', 'based on the excerpt', "
        "'original author', or 'in the style of'.\n"
        "5. TARGET WORD COUNT: Include the exact numeric target word count provided (e.g. '~450 words' "
        "or '~450w'). Never write 'about ~450' or '~450 words technical'.\n"
        "6. STYLE & CHUNK POSITION: Follow each item's `Style` and `Position` strictly.\n\n"
        f"{STYLE_INSTRUCTIONS}\n"
        "Output rules:\n"
        "- Output ONLY the clean prompt text in each `prompt` field (no preamble, no wrapping quotes).\n"
        "- Only include facts from THAT passage — never cross-contaminate across batch items.\n"
        "- Return an entry for EVERY `chunk_id` listed below.\n"
    )
    if is_retry:
        header += (
            "\nTHIS IS A TARGETED RETRY: Each item below lists the exact failed checks from the "
            "previous draft. Fix every listed issue while keeping all contract rules intact.\n"
        )
    header += "\n=== PASSAGES ===\n"

    parts = [header]
    for idx, c in enumerate(batch, 1):
        cid = c["chunk_id"]
        cwc = len(c["text"].split())
        tw = round_words(c["word_count"])
        style = assign_style(cid)
        pos = chunk_position(c)
        cap = ratio_cap_for_style(style)
        max_w = max_prompt_words_for_chunk(cwc, style)
        aim_low = max(25, int(max_w * 0.65))
        aim_high = max(aim_low + 5, int(max_w * 0.88))
        domain = (
            "technical engineering"
            if c.get("category") == "engineering"
            else "analytical / essay"
        )
        block = (
            f"--- ITEM {idx} ---\n"
            f"chunk_id: {cid}\n"
            f"Style: {style}\n"
            f"Max prompt length: STRICTLY <= {max_w} words (aim for {aim_low}-{aim_high} words; "
            f"hard cap is {int(cap * 100)}% of the {cwc}-word passage)\n"
            f"Position: {POSITION_INSTRUCTIONS[pos]}\n"
            f"Domain: {domain}\n"
            f"Target piece length: ~{tw} words\n"
            f"Topic hint: {c.get('title', 'General')}\n"
        )
        if feedback_by_id and cid in feedback_by_id:
            block += f"{feedback_by_id[cid]}\n"
        block += f"Passage:\n{c['text']}\n"
        parts.append(block)

    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Stratified pilot selection (24 rows: 2 per source, mixed positions & styles)
# ---------------------------------------------------------------------------


def select_pilot_chunks(
    rows: list[dict[str, Any]], per_source: int = 2, seed: int = 42
) -> list[dict[str, Any]]:
    """Select 2 rows per source_id (24 total) with balanced chunk positions and prompt styles."""
    rng = random.Random(seed)
    by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_source[r["source_id"]].append(r)

    sources = sorted(
        by_source.keys(),
        key=lambda s: (len({chunk_position(r) for r in by_source[s]}), s),
    )

    pos_counts: Counter[str] = Counter()
    style_counts: Counter[str] = Counter()
    picked: list[dict[str, Any]] = []
    used_docs: set[str] = set()

    for src in sources:
        candidates = list(by_source[src])
        rng.shuffle(candidates)
        chosen_for_src: list[dict[str, Any]] = []
        src_positions: set[str] = set()
        src_styles: set[str] = set()

        for _ in range(per_source):
            best = None
            best_score = None
            for c in candidates:
                if c in chosen_for_src:
                    continue
                p = chunk_position(c)
                st = assign_style(c["chunk_id"])
                score = (
                    pos_counts[p] * 3 + (2 if p in src_positions else 0),
                    style_counts[st] * 2 + (1 if st in src_styles else 0),
                    1 if c["doc_id"] in used_docs else 0,
                )
                if best_score is None or score < best_score:
                    best_score = score
                    best = c
            assert best is not None
            chosen_for_src.append(best)
            p = chunk_position(best)
            st = assign_style(best["chunk_id"])
            pos_counts[p] += 1
            style_counts[st] += 1
            src_positions.add(p)
            src_styles.add(st)
            used_docs.add(best["doc_id"])

        picked.extend(chosen_for_src)

    order = {r["chunk_id"]: i for i, r in enumerate(rows)}
    return sorted(picked, key=lambda r: order[r["chunk_id"]])
