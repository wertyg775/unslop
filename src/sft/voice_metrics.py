"""Stylometric "voice distance" between generated text and the pooled human corpus.

Each text gets a feature vector (sentence rhythm, punctuation, function-word profile, register markers).
A model's distance is the mean |z| of its feature means relative to the human reference, using the
human per-text spread as the scale:  z_f = (mean_model_f - mean_human_f) / std_human_f.
0 = statistically indistinguishable on these features; base Qwen sits well above that.
"""

from __future__ import annotations

import math
import re
from statistics import mean, pstdev

FUNCTION_WORDS = (
    "the a an and but or so because if then that which who this these those it its "
    "i me my we our you your he she they them their is was are were be been being "
    "have has had do does did not no just very really actually also only even still "
    "of in on at to for with from by about as into than like what when where why how"
).split()

_WORD_RE = re.compile(r"[A-Za-z][A-Za-z'’]*")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_CONTRACTION_RE = re.compile(r"\b\w+['’](?:s|t|re|ve|ll|d|m)\b", re.I)


def features(text: str) -> dict[str, float] | None:
    words = _WORD_RE.findall(text)
    n = len(words)
    if n < 40:
        return None
    sents = [s for s in _SENT_SPLIT_RE.split(text.strip()) if _WORD_RE.search(s)]
    slen = [len(_WORD_RE.findall(s)) for s in sents] or [n]
    paras = [p for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]
    lines = [l for l in text.splitlines() if l.strip()]
    per1k = 1000.0 / n
    lw = [w.lower() for w in words]
    f: dict[str, float] = {
        "sent_len_mean": mean(slen),
        "sent_len_std": pstdev(slen) if len(slen) > 1 else 0.0,
        "short_sent_ratio": sum(l <= 6 for l in slen) / len(slen),
        "para_len_words": n / max(len(paras), 1),
        "word_len_mean": mean(len(w) for w in words),
        "comma_per1k": text.count(",") * per1k,
        "semicolon_per1k": text.count(";") * per1k,
        "colon_per1k": text.count(":") * per1k,
        "paren_per1k": text.count("(") * per1k,
        "question_per1k": text.count("?") * per1k,
        "exclaim_per1k": text.count("!") * per1k,
        "emdash_per1k": (text.count("—") + text.count(" -- ")) * per1k,
        "quote_per1k": (text.count('"') + text.count("“") + text.count("”")) * per1k,
        "contraction_per1k": len(_CONTRACTION_RE.findall(text)) * per1k,
        "first_person_per1k": sum(w in ("i", "i'm", "i’m", "i've", "i’ve", "my", "me") for w in lw) * per1k,
        "second_person_per1k": sum(w in ("you", "your", "you're", "you’re") for w in lw) * per1k,
        "bullet_line_ratio": sum(bool(re.match(r"\s*(?:[-*•]|\d+[.)])\s", l)) for l in lines) / max(len(lines), 1),
        "header_lines": sum(bool(re.match(r"\s*#{1,6}\s", l)) for l in lines),
        "bold_per1k": text.count("**") / 2 * per1k,
        "lowercase_sent_start": sum(s.strip()[0].islower() for s in sents if s.strip()) / max(len(sents), 1),
        "ttr_first200": len(set(lw[:200])) / min(n, 200),
    }
    for fw in FUNCTION_WORDS:
        f[f"fw_{fw}"] = lw.count(fw) * per1k
    return f


def profile(texts: list[str]) -> dict[str, tuple[float, float]]:
    """Per-feature (mean, std) over texts."""
    rows = [f for f in (features(t) for t in texts) if f]
    if not rows:
        return {}
    out = {}
    for k in rows[0]:
        vals = [r[k] for r in rows]
        out[k] = (mean(vals), pstdev(vals))
    return out


def distance(model_texts: list[str], human_profile: dict[str, tuple[float, float]]) -> dict:
    """Mean |z| overall, split into style features vs function words, plus the worst-offending features."""
    mp = profile(model_texts)
    if not mp or not human_profile:
        return {"voice_distance": None}
    z = {}
    for k, (hm, hs) in human_profile.items():
        if k not in mp:
            continue
        scale = hs if hs > 1e-9 else 1.0
        z[k] = (mp[k][0] - hm) / scale
    style = [abs(v) for k, v in z.items() if not k.startswith("fw_")]
    fw = [abs(v) for k, v in z.items() if k.startswith("fw_")]
    worst = sorted(z.items(), key=lambda kv: -abs(kv[1]))[:6]
    return {
        "voice_distance": round(mean(abs(v) for v in z.values()), 4),
        "style_distance": round(mean(style), 4) if style else None,
        "function_word_delta": round(mean(fw), 4) if fw else None,
        "worst_features": {k: round(v, 2) for k, v in worst},
    }


def is_finite(x) -> bool:
    return x is not None and not (isinstance(x, float) and math.isnan(x))
