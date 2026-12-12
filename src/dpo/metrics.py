"""Shared prose quality, two-tier AI-slop, structural tick, and lexical diversity metrics."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import asdict, dataclass


def _c(pattern: str) -> re.Pattern[str]:
    return re.compile(pattern, re.IGNORECASE | re.MULTILINE)


A = "['’]"  # straight or curly apostrophe

# Tier 1 — Strong slop signals (3 pts each): specific clichés, structural tics, chatbot framing, fiction tics.
# Trimmed of common human idioms ("not only...but also", "here's the thing", "a mix of X and Y", "couldn't help but").
STRONG_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (name, _c(pat))
    for name, pat in [
        # Core lexical clichés
        ("delve", r"\bdelv(?:e|es|ed|ing)\b"),
        ("tapestry", r"\btapestry\b"),
        ("testament_to", r"\b(?:a |stands? as a )?testament to\b"),
        ("pivotal_role", r"\b(?:pivotal|crucial|vital) role\b"),
        ("todays_fast_paced", rf"\bin today{A}s (?:fast[- ]paced|digital|modern)\b"),
        ("ever_evolving", r"\bever[- ](?:evolving|changing) (?:landscape|world)\b"),
        ("rapidly_evolving", r"\brapidly evolving (?:landscape|world|field)\b"),
        ("game_changer", r"\bgame[- ]changer\b"),
        ("paradigm_shift", r"\bparadigm shift\b"),
        ("gentle_reminder", r"\bgentle reminder\b"),
        ("stark_reminder", r"\bstark reminder\b"),
        ("unlock_potential", r"\bunlock(?:s|ing)? (?:the |your )?(?:full |true )?potential\b"),
        ("navigate_complex", r"\bnavigat(?:e|es|ing) the (?:complexities|intricacies|landscape|world|realm)\b"),
        ("embark_journey", r"\bembark(?:s|ing)? on a (?:journey|quest|adventure)\b"),
        ("serves_beacon", r"\bserves as a (?:beacon|reminder|catalyst|cornerstone|testament)\b"),
        ("underscores", r"\bunderscores? the (?:importance|need|significance|value)\b"),
        ("foster_culture", r"\bfoster(?:s|ing)? a (?:sense|culture|environment) of\b"),
        ("shivers_down", r"\bshivers? (?:ran|run|running|went) down\b"),
        ("breath_didnt_know", rf"\bbreath (?:i|you|he|she|they|we) (?:didn{A}t|hadn{A}t) (?:know|realize)\b"),
        # "Not X, it's Y" & rhetorical punchline structures
        ("not_just_comma", rf"\bit{A}s not just [^\n]{{2,55}}?(?:—|--|,|;)\s*it{A}s\b"),
        ("isnt_just_comma", rf"\b(?:isn{A}t|aren{A}t|wasn{A}t) (?:just|merely|only) [^\n]{{2,55}}?(?:—|--|,|;)\s*(?:it|they){A}"),
        ("not_about_period", rf"\bit{A}s not (?:about )?[^.\n]{{2,55}}\.\s+it{A}s\b"),
        ("rhetorical_setup", r"\bthe (?:result|answer|kicker|catch|best part)\?\s"),
        # Chatbot framing
        ("as_an_ai", r"\bas an ai(?: language model)?\b"),
        ("hope_finds_well", r"\bi hope this (?:email |message )?finds you well\b"),
        ("great_question", r"\b(?:great|excellent|fantastic|good) question\b"),
        ("hope_this_helps", r"\bi hope this helps\b"),
        ("feel_free", r"\bfeel free to (?:reach out|ask|let me know)\b"),
        ("absolutely_right", rf"\byou{A}re absolutely right\b"),
        ("lets_dive_in", rf"\blet{A}s (?:dive|jump|delve) (?:right )?in(?:to)?\b"),
        ("no_fluff", r"\bno fluff\b"),
        # Corporate / purple prose
        ("harness_power", r"\b(?:harness|leverag)(?:e|es|ing)? the power\b"),
        ("in_the_realm", r"\bin the (?:realm|world|landscape) of\b"),
        ("myriad_plethora", r"\b(?:a|the) (?:myriad|plethora) of\b"),
        ("indelible_mark", r"\bindelible mark\b"),
        ("nestled", r"\bnestled (?:in|among|between|within)\b"),
        ("rich_heritage", r"\b(?:rich|vibrant) (?:cultural )?(?:heritage|history|tapestry)\b"),
        ("important_to_note", rf"\bit(?:{A}s| is) (?:important|worth|crucial) (?:to note|noting|to remember|to recognize)\b"),
        ("whether_seasoned", rf"\bwhether you{A}re a (?:seasoned|beginner|novice)\b"),
        ("dance_symphony", r"\bthe (?:dance|symphony|interplay|kaleidoscope) of\b"),
        ("seamless_integ", r"\bseamless(?:ly)? integrat\w*\b"),
        ("double_edged_sword", r"\bdouble[- ]edged sword\b"),
        ("at_end_of_day", r"\bat the end of the day\b"),
        # Fiction tics
        ("voice_whisper", r"\bvoice (?:barely|little more than|just) (?:above )?a whisper\b"),
        ("eyes_sparkle", r"\beyes (?:sparkl|glint|twinkl|danc)\w* with (?:mischief|amusement)\b"),
        ("eyes_widened", r"\beyes widened\b"),
        ("knuckles_white", r"\bknuckles (?:turned|went) white\b"),
        ("smile_tugged", r"\b(?:smile|grin) tugg(?:ed|ing) at\b"),
        ("air_thick", r"\bthe air (?:was )?(?:thick|heavy|crackling|charged) with\b"),
        ("hung_heavy", r"\bhung heavy in the air\b"),
        ("smell_ozone", r"\b(?:smell|scent|tang) of ozone\b"),
        ("maybe_just_maybe", r"\bmaybe,? just maybe\b"),
        ("sent_shivers", r"\bsent shivers?\b"),
        ("little_did_know", r"\blittle did (?:he|she|they|i|we) know\b"),
        ("unspoken_promise", r"\bunspoken (?:understanding|promise|agreement)\b"),
        ("default_names", r"\b(?:elara|lyra|kael|seraphina|thorne)\b"),
    ]
]

# Tier 2 — Weak slop signals (1 pt each, scored strictly by density per 1k words, never as hard single hits).
WEAK_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (w, _c(rf"\b{pat}\b"))
    for w, pat in [
        ("realm", r"realm"),
        ("multifaceted", r"multifaceted"),
        ("meticulous", r"meticulous(?:ly)?"),
        ("intricate", r"intricate"),
        ("nuanced", r"nuanced"),
        ("robust", r"robust"),
        ("seamless", r"seamless(?:ly)?"),
        ("leverage", r"leverag(?:e|es|ing)"),
        ("elevate", r"elevat(?:e|es|ing)"),
        ("showcase", r"showcas(?:e|es|ing)"),
        ("boast", r"boasts?"),
        ("paramount", r"paramount"),
        ("commendable", r"commendable"),
        ("holistic", r"holistic"),
        ("transformative", r"transformative"),
        ("groundbreaking", r"groundbreaking"),
        ("cutting_edge", r"cutting[- ]edge"),
        ("unparalleled", r"unparalleled"),
        ("unwavering", r"unwavering"),
        ("bolster", r"bolster(?:s|ing)?"),
        ("streamline", r"streamlin(?:e|es|ing)"),
        ("vibrant", r"vibrant"),
        ("bustling", r"bustling"),
        ("captivating", r"captivating"),
        ("enigmatic", r"enigmatic"),
        ("resonate", r"resonat(?:e|es|ing)"),
        ("landscape", r"landscape"),
        ("crucial", r"crucial"),
        ("moreover", r"moreover"),
        ("furthermore", r"furthermore"),
        ("additionally", r"additionally"),
    ]
]

SYCOPHANTIC_OPENER_RE = _c(
    rf"^\s*(?:"
    rf"sure[!.,:]|"
    rf"certainly[!.,:]|"
    rf"of course[!.,:]|"
    rf"absolutely[!.,:]|"
    rf"great[!:]|"
    rf"great question[!.,:]|"
    rf"that{A}s a great (?:question|point)|"
    rf"here(?:{A}s| is) (?:a|an|the) .{{0,60}}(?:essay|take|post|piece|breakdown|draft|response|overview|article)[:.\n]"
    rf")"
)

HARD_REFUSAL_RE = _c(
    rf"^\s*(?:"
    rf"i(?:{A}m| am) sorry,? (?:but )?i can(?:{A}t|not)|"
    rf"i cannot (?:fulfill|assist|help|write|generate)|"
    rf"as an ai(?: language model)?,"
    rf")"
)

# Structural / formatting rate detectors
BOLD_LEAD_BULLET_RE = _c(r"^\s*(?:[-*•+]|\d+[.)])\s+\*\*[^*\n]{2,80}:?\*\*")
WRAPUP_ENDING_RE = _c(r"^(?:in summary|overall|ultimately|in conclusion|to summarize|to wrap up)\b")
TRICOLON_RE = _c(r"\b[a-z]{3,},\s+[a-z]{3,},?\s+and\s+[a-z]{3,}\b")

STRONG_WEIGHT = 3
WEAK_WEIGHT = 1


@dataclass
class ProseMetrics:
    word_count: int
    char_count: int
    strong_slop_hits: int
    weak_slop_hits: int
    slop_hits: int  # alias of strong_slop_hits for backwards compatibility
    slop_per_1k: float  # strong hits per 1k words
    weighted_slop_per_1k: float  # (3*strong + weak) per 1k words
    slop_matched: list[str]
    weak_matched: list[str]
    bullet_line_ratio: float
    bold_lead_bullets: int
    header_count: int
    em_dash_per_1k: float
    tricolon_per_1k: float
    has_sycophantic_opener: bool
    has_wrapup_ending: bool
    has_hard_refusal: bool
    is_repetitive: bool
    ttr: float
    distinct_2: float

    def to_dict(self) -> dict:
        return asdict(self)


def has_repetition_loop(text: str, ngram: int = 6, max_repeats: int = 4) -> bool:
    """Detect degenerate generation loops (same 6-gram repeated >=4 times)."""
    toks = re.findall(r"[a-z0-9']+", text.lower())
    if len(toks) < ngram * max_repeats:
        return False
    counts = Counter(tuple(toks[i : i + ngram]) for i in range(len(toks) - ngram + 1))
    return bool(counts and counts.most_common(1)[0][1] >= max_repeats)


def ngram_jaccard(a: str, b: str, n: int = 5) -> float:
    """Normalized n-gram Jaccard similarity between two texts."""
    ta = re.findall(r"[a-z0-9]+", a.lower())
    tb = re.findall(r"[a-z0-9]+", b.lower())
    if len(ta) < n or len(tb) < n:
        return 0.0
    sa = {tuple(ta[i : i + n]) for i in range(len(ta) - n + 1)}
    sb = {tuple(tb[i : i + n]) for i in range(len(tb) - n + 1)}
    union = len(sa | sb)
    return len(sa & sb) / union if union else 0.0


def score_prose(text: str) -> ProseMetrics:
    """Compute two-tier slop density, structural ticks, refusal flags, and lexical diversity."""
    words = text.split()
    wc = len(words)
    cc = len(text)

    slop_matched: list[str] = []
    strong_hits = 0
    for name, pat in STRONG_PATTERNS:
        matches = pat.findall(text)
        if matches:
            strong_hits += len(matches)
            slop_matched.append(name)

    weak_matched: list[str] = []
    weak_hits = 0
    for name, pat in WEAK_PATTERNS:
        matches = pat.findall(text)
        if matches:
            weak_hits += len(matches)
            weak_matched.append(name)

    denom = max(wc, 1)
    slop_per_1k = (strong_hits / denom) * 1000.0
    weighted_slop_per_1k = ((STRONG_WEIGHT * strong_hits + WEAK_WEIGHT * weak_hits) / denom) * 1000.0

    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    bullet_lines = sum(1 for ln in lines if re.match(r"^(?:[-*•+]|\d+[.)])\s+", ln))
    bullet_ratio = bullet_lines / max(len(lines), 1)
    bold_lead_bullets = len(BOLD_LEAD_BULLET_RE.findall(text))

    header_count = sum(
        1 for ln in lines if re.match(r"^#{1,6}\s+\S", ln) or re.match(r"^\*\*[^*]{3,80}\*\*:?$", ln)
    )

    em_dashes = text.count("—") + text.count(" -- ")
    em_dash_per_1k = (em_dashes / denom) * 1000.0
    tricolon_per_1k = (len(TRICOLON_RE.findall(text)) / denom) * 1000.0

    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    last_para = paras[-1] if paras else ""
    has_wrapup = bool(WRAPUP_ENDING_RE.search(last_para))

    alpha_toks = re.findall(r"[a-zA-Z]{2,}", text.lower())
    ttr = len(set(alpha_toks)) / max(len(alpha_toks), 1)
    bigrams = list(zip(alpha_toks, alpha_toks[1:]))
    distinct_2 = len(set(bigrams)) / max(len(bigrams), 1)

    return ProseMetrics(
        word_count=wc,
        char_count=cc,
        strong_slop_hits=strong_hits,
        weak_slop_hits=weak_hits,
        slop_hits=strong_hits,
        slop_per_1k=round(slop_per_1k, 2),
        weighted_slop_per_1k=round(weighted_slop_per_1k, 2),
        slop_matched=slop_matched,
        weak_matched=weak_matched,
        bullet_line_ratio=round(bullet_ratio, 4),
        bold_lead_bullets=bold_lead_bullets,
        header_count=header_count,
        em_dash_per_1k=round(em_dash_per_1k, 2),
        tricolon_per_1k=round(tricolon_per_1k, 2),
        has_sycophantic_opener=bool(SYCOPHANTIC_OPENER_RE.search(text)),
        has_wrapup_ending=has_wrapup,
        has_hard_refusal=bool(HARD_REFUSAL_RE.search(text)),
        is_repetitive=has_repetition_loop(text),
        ttr=round(ttr, 4),
        distinct_2=round(distinct_2, 4),
    )


def summarize_metrics(metrics_list: list[ProseMetrics]) -> dict:
    """Aggregate a list of ProseMetrics into a compact summary dict."""
    n = len(metrics_list)
    if n == 0:
        return {"count": 0}
    total_words = max(sum(m.word_count for m in metrics_list), 1)
    total_strong = sum(m.strong_slop_hits for m in metrics_list)
    total_weak = sum(m.weak_slop_hits for m in metrics_list)
    weighted_total = STRONG_WEIGHT * total_strong + WEAK_WEIGHT * total_weak
    return {
        "count": n,
        "avg_words": round(total_words / n, 1),
        "weighted_slop_per_1k": round((weighted_total / total_words) * 1000.0, 2),
        "slop_per_1k_words": round((total_strong / total_words) * 1000.0, 2),
        "weak_slop_per_1k": round((total_weak / total_words) * 1000.0, 2),
        "pct_with_any_slop": round(100.0 * sum(m.strong_slop_hits > 0 for m in metrics_list) / n, 1),
        "avg_bullet_ratio": round(sum(m.bullet_line_ratio for m in metrics_list) / n, 4),
        "avg_bold_bullets": round(sum(m.bold_lead_bullets for m in metrics_list) / n, 2),
        "avg_headers_per_doc": round(sum(m.header_count for m in metrics_list) / n, 2),
        "em_dash_per_1k_words": round(sum(m.em_dash_per_1k for m in metrics_list) / n, 2),
        "tricolon_per_1k_words": round(sum(m.tricolon_per_1k for m in metrics_list) / n, 2),
        "pct_sycophantic_opener": round(100.0 * sum(m.has_sycophantic_opener for m in metrics_list) / n, 1),
        "pct_wrapup_ending": round(100.0 * sum(m.has_wrapup_ending for m in metrics_list) / n, 1),
        "pct_hard_refusal": round(100.0 * sum(m.has_hard_refusal for m in metrics_list) / n, 1),
        "avg_ttr": round(sum(m.ttr for m in metrics_list) / n, 4),
        "avg_distinct_2": round(sum(m.distinct_2 for m in metrics_list) / n, 4),
    }
