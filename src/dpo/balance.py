"""Source balancing: cap every source at the same number of chunks so the blended voice weights authors equally.

Writes a separate file and never modifies train.jsonl, so the cap can be raised later.

  uv run balance-sources                 # cap = size of the smallest source group (poteto: 78)
  uv run balance-sources --cap 110       # looser cap

Downsampling spreads picks across documents (round-robin over a seeded shuffle of docs, earliest chunk
of each doc first), so a source with few long articles isn't represented by just a handful of them.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path

DEFAULT_DATASET_DIR = Path(__file__).resolve().parents[1] / "dataset"

# Sources that are one author and should share a single quota.
SOURCE_GROUPS = {"poteto_blog": "poteto", "poteto_x": "poteto"}


# Scrape boilerplate that must not be learned as "voice": dynomight's related-post footer
# ("Title · tag tag" lines) and Bits about Money's newsletter sign-off.
_FOOTER_LINKS_RE = re.compile(r"(?:\n\n[^\n]{3,140} · [A-Za-z][^\n]{0,80})+\s*$")
_BAM_SIGNOFF_RE = re.compile(
    r"\n*Want more essays in your inbox\?\s*\n+\s*I write about the intersection of tech and finance, "
    r"approximately monthly\. It[’']s free\.\s*$"
)


def clean_text(text: str) -> str:
    text = _FOOTER_LINKS_RE.sub("", text)
    text = _BAM_SIGNOFF_RE.sub("", text)
    return text.rstrip()


def group_of(row: dict) -> str:
    return SOURCE_GROUPS.get(row["source_id"], row["source_id"])


def select_balanced(rows: list[dict], cap: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    by_group: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_group[group_of(r)].append(r)

    picked: list[dict] = []
    for group in sorted(by_group):
        g_rows = by_group[group]
        if len(g_rows) <= cap:
            picked.extend(g_rows)
            continue
        by_doc: dict[str, list[dict]] = defaultdict(list)
        for r in g_rows:
            by_doc[r["doc_id"]].append(r)
        queues = [sorted(v, key=lambda r: r["chunk_index"]) for _, v in sorted(by_doc.items())]
        rng.shuffle(queues)
        chosen: list[dict] = []
        while len(chosen) < cap:
            for q in queues:
                if q and len(chosen) < cap:
                    chosen.append(q.pop(0))
        picked.extend(chosen)

    order = {r["chunk_id"]: i for i, r in enumerate(rows)}
    return sorted(picked, key=lambda r: order[r["chunk_id"]])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    ap.add_argument("--split", default="train")
    ap.add_argument("--cap", type=int, default=None, help="Chunks per source group (default: smallest group's size)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    in_path = args.dataset_dir / f"{args.split}.jsonl"
    rows = [json.loads(l) for l in in_path.open(encoding="utf-8") if l.strip()]

    sizes: dict[str, int] = defaultdict(int)
    for r in rows:
        sizes[group_of(r)] += 1
    cap = args.cap or min(sizes.values())

    picked = select_balanced(rows, cap, args.seed)
    out_path = args.dataset_dir / f"{args.split}_balanced.jsonl"
    n_cleaned = 0
    with out_path.open("w", encoding="utf-8") as f:
        for r in picked:
            cleaned = clean_text(r["text"])
            if cleaned != r["text"]:
                n_cleaned += 1
                r = {**r, "text": cleaned, "word_count": len(cleaned.split()), "boilerplate_stripped": True}
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    p_chunks: dict[str, int] = defaultdict(int)
    p_docs: dict[str, set] = defaultdict(set)
    p_words: dict[str, int] = defaultdict(int)
    for r in picked:
        g = group_of(r)
        p_chunks[g] += 1
        p_docs[g].add(r["doc_id"])
        p_words[g] += r["word_count"]
    print(f"[Balance] stripped scrape boilerplate from {n_cleaned} chunks", flush=True)
    print(f"[Balance] cap={cap} | {len(rows)} -> {len(picked)} chunks, "
          f"{sum(r['word_count'] for r in rows)} -> {sum(p_words.values())} words -> {out_path}")
    for g in sorted(p_chunks, key=lambda g: -sizes[g]):
        print(f"  {g:15s} {sizes[g]:4d} -> {p_chunks[g]:3d} chunks | docs={len(p_docs[g]):3d} | words={p_words[g]}")


if __name__ == "__main__":
    main()
