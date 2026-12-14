"""Generation eval for voice SFT: base + every checkpoint of one or more runs.

  uv run eval-sft --runs checkpoints/voice_lr1e5_e3_r32            # base + all checkpoint-*/ + final/
  uv run eval-sft --runs checkpoints/A checkpoints/B --every 2     # every 2nd checkpoint
  uv run eval-sft --score-only --out eval_results/sft/<tag>         # rescore saved generations (CPU)

Eval sets
  heldout : prompts_v2/eval.jsonl, stratified by source. Content-carrying prompts with a human reference text.
  unseen  : 50 prompts not derived from any scraped post (generalisation; no content brief).
  sanity  : 16 short factual/coding checks (capability regression).

Per checkpoint (one curve row each)
  gate      : % repetition loops, % hit max_tokens without EOS, distinct-2. A failing checkpoint is disqualified.
  voice     : stylometric distance to the pooled human eval texts (sft/voice_metrics.py); 0 = indistinguishable.
  coverage  : share of the prompt's specifics that appear in the output (heldout).
  invented  : specifics in the output that are in neither the prompt nor common words, per 1k words (fabrication proxy).
  slop      : data.metrics summary; length ratio vs target words; sanity %.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

from data.eval_prompts import SANITY_CHECKS, UNSEEN_WRITING_PROMPTS
from data.metrics import has_repetition_loop, score_prose, summarize_metrics
from data.prompts_v2 import compute_specifics_recall, extract_chunk_specifics
from sft import voice_metrics as voice
from sft.helpers import DEFAULT_MODEL, PROMPTS_DIR, SFT_EVAL_DIR, load_pairs, read_jsonl, strip_thinking, write_jsonl

_SENT_RE = re.compile(r"(?<=[.!?])\s+")


def sentence_loop(text: str, min_repeats: int = 3) -> bool:
    sents = [s.strip().lower() for s in _SENT_RE.split(text) if len(s.split()) >= 4]
    return bool(sents) and Counter(sents).most_common(1)[0][1] >= min_repeats


def heldout_subset(n_per_source: int, seed: int) -> list[dict]:
    rows = load_pairs(PROMPTS_DIR / "eval.jsonl")
    rng = random.Random(seed)
    by_src: dict[str, list[dict]] = {}
    for r in rows:
        src = "poteto" if r["source_id"].startswith("poteto") else r["source_id"]
        by_src.setdefault(src, []).append(r)
    out = []
    for k in sorted(by_src):
        v = by_src[k][:]
        rng.shuffle(v)
        out.extend(v[:n_per_source])
    return out


def discover_targets(run_dirs: list[Path], every: int) -> list[tuple[str, Path, float | None]]:
    """(label, adapter_dir, epoch) for each checkpoint-* (sorted by step) and final/ of each run."""
    targets = []
    for rd in run_dirs:
        ckpts = sorted(rd.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
        ckpts = ckpts[every - 1 :: every] if every > 1 else ckpts
        for c in ckpts:
            ep = None
            st = c / "trainer_state.json"
            if st.exists():
                ep = round(json.loads(st.read_text()).get("epoch", 0.0), 3)
            targets.append((f"{rd.name}@{c.name.split('-')[1]}", c, ep))
        if (rd / "final").exists():
            cfg = rd / "run_config.json"
            ep = json.loads(cfg.read_text())["hyperparams"]["epochs"] if cfg.exists() else None
            targets.append((f"{rd.name}@final", rd / "final", ep))
    return targets


def generate(model: str, targets, items: list[dict], out_dir: Path, max_tokens: int, gpu_mem: float, seed: int,
             include_base: bool, decode: dict | None = None, suffix: str = "") -> None:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    from sft.helpers import format_prompt

    tok = AutoTokenizer.from_pretrained(model)
    texts = [format_prompt(tok, it["prompt"]) for it in items]
    rank = 8
    for _, ad, _ in targets:
        cfg = ad / "adapter_config.json"
        if cfg.exists():
            rank = max(rank, int(json.loads(cfg.read_text()).get("r", 8)))
    llm = LLM(model=model, dtype="bfloat16", gpu_memory_utilization=gpu_mem, max_model_len=4096,
              enable_lora=bool(targets), max_lora_rank=rank, seed=seed)
    decode = decode or {}
    write_p = SamplingParams(temperature=decode.get("temperature", 0.7), top_p=decode.get("top_p", 0.95),
                             top_k=decode.get("top_k", -1), presence_penalty=decode.get("presence_penalty", 0.0),
                             repetition_penalty=decode.get("repetition_penalty", 1.0),
                             max_tokens=max_tokens, seed=seed)
    sanity_p = SamplingParams(temperature=0.0, max_tokens=200, seed=seed)

    runs = ([("base", None, 0.0)] if include_base else []) + [
        (label, LoRARequest(label, i + 1, str(ad.resolve())), ep) for i, (label, ad, ep) in enumerate(targets)
    ]
    for label, lora, ep in runs:
        label = label + suffix
        path = out_dir / f"generations_{label}.jsonl"
        if path.exists():
            print(f"[eval-sft] skip {label} (exists)", flush=True)
            continue
        params = [sanity_p if it["set"] == "sanity" else write_p for it in items]
        outs = llm.generate(texts, params, lora_request=lora)
        rows = []
        for it, o in zip(items, outs):
            c = o.outputs[0]
            rows.append({**it, "label": label, "epoch": ep, "response": strip_thinking(c.text),
                         "finish_reason": c.finish_reason, "gen_tokens": len(c.token_ids)})
        write_jsonl(path, rows)
        print(f"[eval-sft] generated {label}", flush=True)


def score_rows(rows: list[dict], human_profile: dict) -> dict:
    writing = [r for r in rows if r["set"] in ("heldout", "unseen")]
    held = [r for r in rows if r["set"] == "heldout"]
    unseen = [r for r in rows if r["set"] == "unseen"]
    sanity = [r for r in rows if r["set"] == "sanity"]

    pm = [score_prose(r["response"]) for r in writing]
    loops = [has_repetition_loop(r["response"]) or sentence_loop(r["response"]) for r in writing]
    cut = [r.get("finish_reason") == "length" for r in writing]

    cov, inv_rates = [], []
    for r in held:
        rec, _, _ = compute_specifics_recall(r["response"], r["prompt"])
        cov.append(rec)
        words = max(len(r["response"].split()), 1)
        prompt_l = r["prompt"].lower()
        novel = [t for t in extract_chunk_specifics(r["response"]) if t.lower() not in prompt_l]
        inv_rates.append(1000.0 * len(novel) / words)
    length_ratio = [len(r["response"].split()) / r["target_words"] for r in held if r.get("target_words")]

    slop = summarize_metrics(pm)
    d2 = [m.distinct_2 for m in pm]
    out = {
        "n_writing": len(writing),
        "pct_loop": round(100 * sum(loops) / max(len(loops), 1), 1),
        "pct_cutoff": round(100 * sum(cut) / max(len(cut), 1), 1),
        "distinct_2": round(sum(d2) / max(len(d2), 1), 4),
        "weighted_slop_per_1k": slop.get("weighted_slop_per_1k"),
        "pct_wrapup": slop.get("pct_wrapup_ending"),
        "em_dash_per_1k": slop.get("em_dash_per_1k_words"),
        "avg_words": slop.get("avg_words"),
        "coverage": round(sum(cov) / max(len(cov), 1), 4) if cov else None,
        "invented_per_1k": round(sum(inv_rates) / max(len(inv_rates), 1), 2) if inv_rates else None,
        "length_ratio": round(sum(length_ratio) / max(len(length_ratio), 1), 3) if length_ratio else None,
        "sanity_pct": round(100 * sum(bool(re.search(r["pattern"], r["response"], re.I | re.S)) for r in sanity)
                            / max(len(sanity), 1), 1) if sanity else None,
    }
    vh = voice.distance([r["response"] for r in held], human_profile)
    vu = voice.distance([r["response"] for r in unseen], human_profile)
    out["voice_heldout"] = vh.get("voice_distance")
    out["voice_unseen"] = vu.get("voice_distance")
    out["fw_delta_heldout"] = vh.get("function_word_delta")
    out["worst_features_heldout"] = vh.get("worst_features")
    # Degeneracy gate (src/VOICE_SFT_PLAN.md section 4)
    # loop detector has some false positives on legit restatement (checked by hand), so allow <= 3%
    out["gate_pass"] = out["pct_loop"] <= 3.0 and out["pct_cutoff"] <= 5.0 and out["distinct_2"] >= 0.905 - 0.05
    return out


def score_dir(out_dir: Path) -> list[dict]:
    eval_rows = load_pairs(PROMPTS_DIR / "eval.jsonl")
    human_profile = voice.profile([r["chosen"] for r in eval_rows])

    table = []
    # Human reference row: the held-out chosen texts as if they were outputs.
    held_items = [json.loads(l) for l in (out_dir / "items.jsonl").open()] if (out_dir / "items.jsonl").exists() else []
    hum = [{**it, "response": it["chosen"], "finish_reason": "stop"} for it in held_items if it["set"] == "heldout"]
    if hum:
        table.append({"label": "human_ref", "epoch": None, **score_rows(hum, human_profile)})
    for path in sorted(out_dir.glob("generations_*.jsonl")):
        rows = read_jsonl(path)
        table.append({"label": rows[0]["label"], "epoch": rows[0].get("epoch"), **score_rows(rows, human_profile)})
    order = {"human_ref": -2, "base": -1}
    table.sort(key=lambda r: (order.get(r["label"], 0), r["label"].split("@")[0],
                              r["epoch"] if r["epoch"] is not None else 99))
    (out_dir / "curve_gen.json").write_text(json.dumps(table, indent=2) + "\n")
    write_report(out_dir, table)
    plot_curves(out_dir, table)
    return table


def write_report(out_dir: Path, table: list[dict]) -> None:
    cols = [("label", "checkpoint"), ("epoch", "epoch"), ("gate_pass", "gate"), ("pct_loop", "loop%"),
            ("pct_cutoff", "cutoff%"), ("distinct_2", "distinct-2"), ("voice_heldout", "voice↓ (held)"),
            ("voice_unseen", "voice↓ (unseen)"), ("coverage", "coverage↑"), ("invented_per_1k", "invented/1k"),
            ("weighted_slop_per_1k", "slop/1k↓"), ("pct_wrapup", "wrap-up%"), ("length_ratio", "len ratio"),
            ("sanity_pct", "sanity%")]
    lines = ["# Voice SFT generation eval", "",
             "| " + " | ".join(c[1] for c in cols) + " |", "|" + "---|" * len(cols)]
    for r in table:
        cells = []
        for k, _ in cols:
            v = r.get(k)
            cells.append("—" if v is None else ("✅" if v is True else "❌" if v is False else str(v)))
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "Worst voice features (z vs human, held-out):", ""]
    for r in table:
        lines.append(f"- `{r['label']}`: {r.get('worst_features_heldout')}")
    (out_dir / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:len(table) + 4]), flush=True)


def plot_curves(out_dir: Path, table: list[dict]) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    runs: dict[str, list[dict]] = {}
    for r in table:
        if "@" in r["label"] and r["epoch"] is not None:
            runs.setdefault(r["label"].split("@")[0], []).append(r)
    base = next((r for r in table if r["label"] == "base"), None)
    human = next((r for r in table if r["label"] == "human_ref"), None)
    metrics = [("voice_heldout", "voice distance ↓"), ("coverage", "content coverage ↑"),
               ("weighted_slop_per_1k", "slop / 1k ↓"), ("distinct_2", "distinct-2"),
               ("invented_per_1k", "invented specifics / 1k"), ("pct_loop", "% looping")]
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    for ax, (k, title) in zip(axes.flat, metrics):
        for name, rows in runs.items():
            pts = sorted((r["epoch"], r[k]) for r in rows if r.get(k) is not None)
            if pts:
                ax.plot(*zip(*pts), marker="o", label=name)
        if base and base.get(k) is not None:
            ax.axhline(base[k], color="gray", ls="--", label="base")
        if human and human.get(k) is not None:
            ax.axhline(human[k], color="green", ls=":", label="human")
        ax.set_title(title)
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
    axes.flat[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out_dir / "gen_curve.png", dpi=110)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--runs", type=Path, nargs="*", default=[])
    ap.add_argument("--every", type=int, default=1, help="Evaluate every Nth checkpoint (final always included)")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--heldout-per-source", type=int, default=8)
    ap.add_argument("--no-base", action="store_true")
    ap.add_argument("--max-tokens", type=int, default=1400)
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--score-only", action="store_true")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--presence-penalty", type=float, default=1.5, help="Qwen-recommended; without it SFT models loop ~30%%")
    ap.add_argument("--repetition-penalty", type=float, default=1.0)
    ap.add_argument("--suffix", default="", help="Appended to every generation label (for decoding variants)")
    ap.add_argument("--only", nargs="*", default=None, help="Keep only checkpoints whose label ends with one of these (e.g. @final @60)")
    args = ap.parse_args()

    out_dir = args.out or (SFT_EVAL_DIR / ("_".join(r.name for r in args.runs) or "base"))
    out_dir.mkdir(parents=True, exist_ok=True)
    if not args.score_only:
        items = [{"set": "heldout", "id": r["chunk_id"], "source_id": r["source_id"], "prompt": r["prompt"],
                  "chosen": r["chosen"], "target_words": r.get("target_words"),
                  "chunk_position": r.get("chunk_position")} for r in heldout_subset(args.heldout_per_source, args.seed)]
        items += [{"set": "unseen", "id": u["id"], "prompt": u["prompt"]} for u in UNSEEN_WRITING_PROMPTS]
        items += [{"set": "sanity", "id": s["id"], "prompt": s["prompt"], "pattern": s["pattern"]} for s in SANITY_CHECKS]
        write_jsonl(out_dir / "items.jsonl", items)
        targets = discover_targets(args.runs, args.every)
        if args.only:
            targets = [t for t in targets if any(t[0].endswith(o) for o in args.only)]
        decode = {"temperature": args.temperature, "top_p": args.top_p, "top_k": args.top_k,
                  "presence_penalty": args.presence_penalty, "repetition_penalty": args.repetition_penalty}
        print(f"[eval-sft] {len(items)} items x {len(targets) + (not args.no_base)} models -> {out_dir}", flush=True)
        generate(args.model, targets, items, out_dir, args.max_tokens, args.gpu_mem, args.seed, not args.no_base,
                 decode, args.suffix)
    score_dir(out_dir)


if __name__ == "__main__":
    main()
