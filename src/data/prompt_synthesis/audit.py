"""Summary statistics over a synthesized prompt file.

  uv run python -m data.prompt_synthesis.audit dataset/prompts_v2/train.jsonl
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from data.jsonl import read_jsonl
from data.prompt_synthesis.checks import find_first_person_or_narrator
from data.prompt_synthesis.spec import MAX_SHARED_NGRAM, MIN_SPECIFICS_RECALL, ratio_cap_for_style

# ---------------------------------------------------------------------------
# Audit & summary report CLI
# ---------------------------------------------------------------------------


def _pct(vals: list[float | int], q: float) -> float | int:
    idx = min(len(vals) - 1, max(0, int(round(q * (len(vals) - 1)))))
    return vals[idx]


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"count": 0}
    recalls = sorted(float(r["specifics_recall"]) for r in rows)
    ngrams = sorted(int(r["max_shared_ngram"]) for r in rows)
    ratios = sorted(
        float(
            r.get(
                "prompt_chunk_ratio",
                round(len(r["prompt"].split()) / max(len(r["chosen"].split()), 1), 4),
            )
        )
        for r in rows
    )
    pwcs = sorted(len(r["prompt"].split()) for r in rows)

    passed = sum(1 for r in rows if r.get("passed"))
    recall_ok = sum(1 for r in rows if float(r["specifics_recall"]) >= MIN_SPECIFICS_RECALL)
    ngram_ok = sum(1 for r in rows if int(r["max_shared_ngram"]) <= MAX_SHARED_NGRAM)
    ratio_ok = sum(
        1
        for r in rows
        if len(r["prompt"].split()) / max(len(r["chosen"].split()), 1)
        <= ratio_cap_for_style(r["prompt_style"])
    )
    no_fp_ok = sum(1 for r in rows if not find_first_person_or_narrator(r["prompt"]))
    retried = sum(1 for r in rows if int(r.get("attempts", 1)) > 1)

    by_style_ratios: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        by_style_ratios[r["prompt_style"]].append(
            round(len(r["prompt"].split()) / max(len(r["chosen"].split()), 1), 4)
        )
    ratio_by_style = {}
    for st, vals in sorted(by_style_ratios.items()):
        svals = sorted(vals)
        cap = ratio_cap_for_style(st)
        ratio_by_style[st] = {
            "count": len(svals),
            "cap": cap,
            "under_cap": sum(1 for v in svals if v <= cap),
            "min": svals[0],
            "median": round(statistics.median(svals), 4),
            "mean": round(statistics.mean(svals), 4),
            "p90": _pct(svals, 0.90),
            "max": svals[-1],
        }

    return {
        "count": len(rows),
        "passed_all": passed,
        "pass_rate": round(passed / len(rows), 4),
        "recall_ge_0.8": recall_ok,
        "ngram_le_5": ngram_ok,
        "ratio_under_cap": ratio_ok,
        "no_first_person_or_narrator": no_fp_ok,
        "retried": retried,
        "recall_stats": {
            "min": recalls[0],
            "p10": _pct(recalls, 0.10),
            "p25": _pct(recalls, 0.25),
            "median": round(statistics.median(recalls), 4),
            "mean": round(statistics.mean(recalls), 4),
            "p90": _pct(recalls, 0.90),
            "max": recalls[-1],
        },
        "ngram_stats": {
            "min": ngrams[0],
            "median": statistics.median(ngrams),
            "mean": round(statistics.mean(ngrams), 2),
            "p90": _pct(ngrams, 0.90),
            "max": ngrams[-1],
            "histogram": dict(sorted(Counter(ngrams).items())),
        },
        "ratio_stats": {
            "min": ratios[0],
            "p10": _pct(ratios, 0.10),
            "p25": _pct(ratios, 0.25),
            "median": round(statistics.median(ratios), 4),
            "mean": round(statistics.mean(ratios), 4),
            "p90": _pct(ratios, 0.90),
            "max": ratios[-1],
            "by_style": ratio_by_style,
        },
        "prompt_words": {
            "min": pwcs[0],
            "median": statistics.median(pwcs),
            "mean": round(statistics.mean(pwcs), 1),
            "p90": _pct(pwcs, 0.90),
            "max": pwcs[-1],
        },
        "styles": dict(sorted(Counter(r["prompt_style"] for r in rows).items())),
        "positions": dict(sorted(Counter(r["chunk_position"] for r in rows).items())),
        "sources": dict(sorted(Counter(r["source_id"] for r in rows).items())),
        "failed_rows": [
            {
                "chunk_id": r["chunk_id"],
                "source_id": r["source_id"],
                "style": r["prompt_style"],
                "position": r["chunk_position"],
                "specifics_recall": r["specifics_recall"],
                "max_shared_ngram": r["max_shared_ngram"],
                "prompt_chunk_ratio": r.get("prompt_chunk_ratio"),
                "failures": r.get("failures", []),
            }
            for r in rows
            if not r.get("passed")
        ],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Summarize a synthesized prompt file.")
    ap.add_argument("path", type=Path, help="Path to a synthesized prompt JSONL file")
    args = ap.parse_args()
    rows = read_jsonl(args.path)
    print(json.dumps(summarize_rows(rows), indent=2))


if __name__ == "__main__":
    main()
