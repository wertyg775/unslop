"""Prompt-synthesis driver, run through Antigravity's `run_workflow` tool (it injects agent, parallel, log, phase, args).

Args:
  - mode: "pilot" (24 rows from train_balanced -> prompts_v2/pilot.jsonl),
          "train" (858 rows from train_balanced -> prompts_v2/train.jsonl),
          "eval"  (282 rows from eval.jsonl -> prompts_v2/eval.jsonl)
  - batch_size: chunks per agent call (default 8)
  - concurrency: parallel batches per wave (default 6)
  - model: agent model tier (default "inherit")
  - limit: optional cap on rows for quick testing
  - fresh: if True, ignore any existing output file and regenerate from scratch
"""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(WORKSPACES[0]) / "src"))

from data.jsonl import read_jsonl, write_jsonl_atomic
from data.prompt_synthesis.audit import summarize_rows
from data.prompt_synthesis.batches import build_batch_prompt, select_pilot_chunks
from data.prompt_synthesis.checks import check_prompt_quality, format_retry_feedback
from data.prompt_synthesis.spec import assign_style, chunk_position, clean_prompt, round_words

DATASET_DIR = Path(WORKSPACES[0]) / "dataset"
OUT_DIR = DATASET_DIR / "prompts_v2"

MODE = args.get("mode", "pilot")
BATCH_SIZE = int(args.get("batch_size", 8))
CONCURRENCY = int(args.get("concurrency", 6))
MODEL = args.get("model", "inherit")
LIMIT = args.get("limit", None)
FRESH = bool(args.get("fresh", False))

if MODE == "pilot":
    IN_PATH = DATASET_DIR / "train_balanced.jsonl"
    OUT_PATH = OUT_DIR / "pilot.jsonl"
    DEFAULT_SPLIT = "train"
elif MODE == "train":
    IN_PATH = DATASET_DIR / "train_balanced.jsonl"
    OUT_PATH = OUT_DIR / "train.jsonl"
    DEFAULT_SPLIT = "train"
elif MODE == "eval":
    IN_PATH = DATASET_DIR / "eval.jsonl"
    OUT_PATH = OUT_DIR / "eval.jsonl"
    DEFAULT_SPLIT = "eval"
else:
    raise ValueError(f"Unsupported mode: {MODE!r} (expected pilot, train, or eval)")

SCHEMA = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "chunk_id": {"type": "string"},
                    "prompt": {"type": "string"},
                },
                "required": ["chunk_id", "prompt"],
            },
        }
    },
    "required": ["items"],
}


def _better_candidate(new_q: dict, old_q: dict) -> bool:
    """Choose the stronger candidate when neither attempt passed every check."""
    if new_q["passed"] and not old_q["passed"]:
        return True
    if old_q["passed"] and not new_q["passed"]:
        return False

    def _key(q: dict) -> tuple:
        over_ratio = max(0.0, q["prompt_chunk_ratio"] - q["ratio_cap"])
        return (
            -len(q["failures"]),
            min(q["specifics_recall"], 0.8),
            -max(0, q["max_shared_ngram"] - 5),
            -round(over_ratio, 3),
            q["specifics_recall"],
            -q["max_shared_ngram"],
            -q["prompt_chunk_ratio"],
        )

    return _key(new_q) > _key(old_q)


async def run_batch(
    batch_idx: int, total_batches: int, batch: list[dict]
) -> tuple[dict[str, dict], dict]:
    """Generate prompts for one batch, with at most ONE targeted retry for failing rows."""
    t0 = time.monotonic()
    chunk_by_id = {c["chunk_id"]: c for c in batch}
    best_by_id: dict[str, tuple[str, dict, int]] = {}  # cid -> (prompt, quality, attempts)
    feedback_by_id: dict[str, str] = {}
    remaining = list(batch)
    quota_hit = False
    agent_calls = 0
    retry_rows = 0

    for attempt in (1, 2):
        if not remaining or quota_hit:
            break
        if attempt == 2:
            retry_rows = len(remaining)
        suffix = "" if attempt == 1 else f" (retry {len(remaining)})"
        role = f"{MODE} batch {batch_idx + 1}/{total_batches} ({len(remaining)} chunks){suffix}"

        try:
            agent_calls += 1
            res = await agent(
                prompt=build_batch_prompt(
                    remaining,
                    feedback_by_id=feedback_by_id if attempt == 2 else None,
                ),
                schema=SCHEMA,
                role=role,
                type_name="self",
                workspace="inherit",
                model=MODEL,
            )
            items = res.get("items", []) if isinstance(res, dict) else []
            valid_ids = {c["chunk_id"] for c in remaining}
            seen_this_attempt: set[str] = set()

            for item in items:
                cid = str(item.get("chunk_id", "")).strip()
                if cid not in valid_ids:
                    continue
                seen_this_attempt.add(cid)
                p = clean_prompt(str(item.get("prompt", "")))
                c = chunk_by_id[cid]
                st = assign_style(cid)
                pos = chunk_position(c)
                tw = round_words(c["word_count"])
                q = check_prompt_quality(p, c, st, pos, tw)

                if cid not in best_by_id or _better_candidate(q, best_by_id[cid][1]):
                    best_by_id[cid] = (p, q, attempt)
                else:
                    prev_p, prev_q, _ = best_by_id[cid]
                    best_by_id[cid] = (prev_p, prev_q, attempt)

                if not q["passed"]:
                    feedback_by_id[cid] = format_retry_feedback(p, q)

            for cid in valid_ids - seen_this_attempt:
                feedback_by_id[cid] = (
                    "PREVIOUS DRAFT WAS OMITTED — you MUST return a prompt entry for this chunk_id."
                )

        except Exception as e:
            msg = str(e)
            log(f"Batch {batch_idx + 1} attempt {attempt} error: {msg}")
            if (
                "429" in msg
                or "ResourceExhausted" in msg
                or "RESOURCE_EXHAUSTED" in msg
                or "quota" in msg.lower()
            ):
                quota_hit = True
                break

        remaining = [
            c
            for c in batch
            if c["chunk_id"] not in best_by_id or not best_by_id[c["chunk_id"]][1]["passed"]
        ]

    out_rows: dict[str, dict] = {}
    for c in batch:
        cid = c["chunk_id"]
        if cid not in best_by_id:
            continue
        prompt_text, q, attempts = best_by_id[cid]
        out_rows[cid] = {
            "chunk_id": cid,
            "doc_id": c["doc_id"],
            "source_id": c["source_id"],
            "author": c["author"],
            "category": c["category"],
            "title": c["title"],
            "split": c.get("split", DEFAULT_SPLIT),
            "prompt_style": assign_style(cid),
            "chunk_position": chunk_position(c),
            "target_words": round_words(c["word_count"]),
            "prompt": prompt_text,
            "chosen": c["text"],
            "specifics_recall": q["specifics_recall"],
            "max_shared_ngram": q["max_shared_ngram"],
            "prompt_chunk_ratio": q["prompt_chunk_ratio"],
            "specifics_total": q["specifics_total"],
            "specifics_missed": q["specifics_missed"],
            "max_shared_ngram_text": q["max_shared_ngram_text"],
            "attempts": attempts,
            "passed": q["passed"],
            "failures": q["failures"],
        }

    elapsed = round(time.monotonic() - t0, 2)
    stats = {
        "batch_idx": batch_idx,
        "chunks": len(batch),
        "generated": len(out_rows),
        "agent_calls": agent_calls,
        "retry_rows": retry_rows,
        "elapsed_sec": elapsed,
        "quota_hit": quota_hit,
    }
    return out_rows, stats


t_start = time.monotonic()
phase(f"Load {MODE} chunks")
all_chunks = read_jsonl(IN_PATH)
if MODE == "pilot":
    all_chunks = select_pilot_chunks(all_chunks, per_source=2, seed=42)
if LIMIT is not None:
    all_chunks = all_chunks[: int(LIMIT)]

existing_rows = [] if FRESH else read_jsonl(OUT_PATH)
existing_by_id = {r["chunk_id"]: r for r in existing_rows if r.get("prompt")}

pending = [c for c in all_chunks if c["chunk_id"] not in existing_by_id]
log(
    f"Loaded {len(all_chunks)} {MODE} chunks: "
    f"{len(existing_by_id)} cached, {len(pending)} pending"
)

batch_stats: list[dict] = []

if pending:
    by_doc: dict[str, list[dict]] = {}
    for c in pending:
        by_doc.setdefault(c["doc_id"], []).append(c)
    interleaved: list[dict] = []
    doc_queues = list(by_doc.values())
    while doc_queues:
        next_queues = []
        for q in doc_queues:
            interleaved.append(q.pop(0))
            if q:
                next_queues.append(q)
        doc_queues = next_queues

    batches = [
        interleaved[i : i + BATCH_SIZE] for i in range(0, len(interleaved), BATCH_SIZE)
    ]
    total_batches = len(batches)
    log(
        f"Split {len(pending)} pending chunks into {total_batches} batches of <= {BATCH_SIZE} "
        f"(concurrency={CONCURRENCY}, model={MODEL})"
    )

    for wave_start in range(0, total_batches, CONCURRENCY):
        wave_end = min(wave_start + CONCURRENCY, total_batches)
        wave_indices = list(range(wave_start, wave_end))
        phase(
            f"Wave {wave_start // CONCURRENCY + 1} "
            f"(batches {wave_start + 1}-{wave_end}/{total_batches})"
        )

        wave_results = await parallel(
            wave_indices,
            lambda b_idx: run_batch(b_idx, total_batches, batches[b_idx]),
        )

        added = 0
        any_quota_hit = False
        for res_map, st in wave_results:
            batch_stats.append(st)
            if st["quota_hit"]:
                any_quota_hit = True
            for cid, row in res_map.items():
                existing_by_id[cid] = row
                added += 1

        ordered = [
            existing_by_id[c["chunk_id"]]
            for c in all_chunks
            if c["chunk_id"] in existing_by_id
        ]
        write_jsonl_atomic(OUT_PATH, ordered)
        log(f"Checkpoint saved: {len(ordered)}/{len(all_chunks)} total (+{added} in wave)")
        if any_quota_hit:
            log("Quota limit hit (HTTP 429) — stopping cleanly after checkpoint.")
            break

ordered_final = [
    existing_by_id[c["chunk_id"]]
    for c in all_chunks
    if c["chunk_id"] in existing_by_id
]
missing_final = [c["chunk_id"] for c in all_chunks if c["chunk_id"] not in existing_by_id]
total_elapsed = round(time.monotonic() - t_start, 2)

summary = summarize_rows(ordered_final)
print(
    json.dumps(
        {
            "mode": MODE,
            "out_path": str(OUT_PATH),
            "total": len(all_chunks),
            "generated": len(ordered_final),
            "missing": missing_final,
            "elapsed_sec": total_elapsed,
            "batch_stats": batch_stats,
            "summary": summary,
        },
        indent=2,
    )
)
