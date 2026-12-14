"""Steps 1 & 7: Automated slop, formatting, lexical diversity, sanity-check, and blind A/B eval.

Usage examples (on the RTX PRO 6000 machine):
  # Step 1 — Baseline eval before training
  uv run eval-dpo --model Qwen/Qwen3.5-4B --baseline-only

  # Step 7 — Compare Base vs. multiple LoRA checkpoints in a single vLLM pass
  uv run eval-dpo --model Qwen/Qwen3.5-4B \
      --adapters checkpoints/qwen35_4b_b005_lr1e5 checkpoints/qwen35_4b_b010_lr1e5 checkpoints/qwen35_4b_b025_lr1e5

  # Local CPU-only report rebuild (re-scores existing generations_*.jsonl + human reference)
  uv run eval-dpo --score-only
"""

from __future__ import annotations

import argparse
import json
import random
import re
from datetime import datetime, timezone
from pathlib import Path

from data.eval_prompts import SANITY_CHECKS, UNSEEN_WRITING_PROMPTS
from data.prose_metrics import score_prose, summarize_metrics

DEFAULT_DATASET_DIR = Path(__file__).resolve().parents[2] / "dataset"
DEFAULT_EVAL_OUT = Path(__file__).resolve().parents[2] / "eval_results"
DEFAULT_MODEL = "Qwen/Qwen3.5-4B"

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", re.S)


def _strip_thinking(text: str) -> str:
    text = _THINK_BLOCK_RE.sub("", text)
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    return text.strip()



def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _check_sanity(prompt_item: dict[str, str], response: str) -> bool:
    return bool(re.search(prompt_item["pattern"], response, re.I | re.S))


def _format_prompts(tokenizer, prompts: list[str], enable_thinking: bool = False) -> list[str]:
    formatted: list[str] = []
    for p in prompts:
        conv = [{"role": "user", "content": p}]
        try:
            formatted.append(
                tokenizer.apply_chat_template(
                    conv,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=enable_thinking,
                )
            )
        except TypeError:
            formatted.append(
                tokenizer.apply_chat_template(
                    conv,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
    return formatted


def run_vllm_eval(
    base_model: str,
    adapter_dirs: list[Path],
    writing_items: list[dict],
    sanity_items: list[dict],
    out_dir: Path,
    temperature: float,
    top_p: float,
    max_tokens: int,
    tp_size: int,
    gpu_mem: float,
    max_model_len: int,
    seed: int,
    enable_thinking: bool = False,
) -> list[str]:
    """Generate eval responses for base model + all LoRA adapters in a single vLLM engine load."""
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    writing_formatted = _format_prompts(
        tokenizer, [x["prompt"] for x in writing_items], enable_thinking=enable_thinking
    )
    sanity_formatted = _format_prompts(
        tokenizer, [x["prompt"] for x in sanity_items], enable_thinking=enable_thinking
    )

    max_lora_rank = 64
    for ad in adapter_dirs:
        cfg_p = ad / "adapter_config.json"
        if cfg_p.exists():
            r_val = json.loads(cfg_p.read_text(encoding="utf-8")).get("r", 32)
            max_lora_rank = max(max_lora_rank, int(r_val))

    llm = LLM(
        model=base_model,
        dtype="bfloat16",
        tensor_parallel_size=tp_size,
        gpu_memory_utilization=gpu_mem,
        max_model_len=max_model_len,
        enable_lora=bool(adapter_dirs),
        max_lora_rank=max_lora_rank,
    )

    write_params = SamplingParams(temperature=temperature, top_p=top_p, max_tokens=max_tokens, seed=seed)
    sanity_params = SamplingParams(temperature=0.0, max_tokens=160, seed=seed)

    targets: list[tuple[str, LoRARequest | None]] = [("base", None)]
    for idx, ad in enumerate(adapter_dirs, 1):
        targets.append((ad.name, LoRARequest(ad.name, idx, str(ad.resolve()))))

    labels: list[str] = []
    for label, lora_req in targets:
        print(f"[Eval] Generating for `{label}` ({len(writing_items)} writing + {len(sanity_items)} sanity)...", flush=True)
        w_outs = llm.generate(writing_formatted, write_params, lora_request=lora_req)
        s_outs = llm.generate(sanity_formatted, sanity_params, lora_request=lora_req)

        rows: list[dict] = []
        for item, out in zip(writing_items, w_outs):
            txt = _strip_thinking(out.outputs[0].text) if out.outputs else ""
            rows.append(
                {
                    "id": item["id"],
                    "kind": item.get("kind", "unseen"),
                    "topic": item.get("topic", "general"),
                    "prompt": item["prompt"],
                    "response": txt,
                    "metrics": score_prose(txt).to_dict(),
                }
            )
        for item, out in zip(sanity_items, s_outs):
            txt = _strip_thinking(out.outputs[0].text) if out.outputs else ""
            rows.append(
                {
                    "id": item["id"],
                    "kind": "sanity",
                    "prompt": item["prompt"],
                    "response": txt,
                    "passed": _check_sanity(item, txt),
                }
            )

        _write_jsonl(out_dir / f"generations_{label}.jsonl", rows)
        labels.append(label)

    return labels


def build_reports(out_dir: Path, dataset_dir: Path, seed: int = 42) -> dict:
    """Aggregate scores across human reference, base, and all LoRA runs + write blind A/B sheets."""
    gen_files = sorted(out_dir.glob("generations_*.jsonl"))
    # Put `base` first if present
    gen_files.sort(key=lambda p: (0 if p.stem == "generations_base" else 1, p.stem))

    summary_rows: list[dict] = []

    # Include real human reference baseline from eval.jsonl
    eval_chunks = _read_jsonl(dataset_dir / "eval.jsonl")
    if eval_chunks:
        human_ms = [score_prose(r["text"]) for r in eval_chunks]
        hs = summarize_metrics(human_ms)
        hs["label"] = "human_ref (eval.jsonl)"
        hs["sanity_pass_pct"] = None
        summary_rows.append(hs)

    by_label_rows: dict[str, list[dict]] = {}
    for gf in gen_files:
        label = gf.stem.removeprefix("generations_")
        rows = _read_jsonl(gf)
        by_label_rows[label] = rows

        w_rows = [r for r in rows if r.get("kind") != "sanity"]
        s_rows = [r for r in rows if r.get("kind") == "sanity"]

        ms = [score_prose(r["response"]) for r in w_rows]
        agg = summarize_metrics(ms)
        agg["label"] = label
        agg["sanity_pass_pct"] = (
            round(100.0 * sum(bool(r.get("passed")) for r in s_rows) / len(s_rows), 1)
            if s_rows
            else None
        )
        summary_rows.append(agg)

    # Markdown comparison table
    md_lines = [
        "# Anti-Slop Evaluation Report",
        "",
        f"Generated: `{datetime.now(timezone.utc).isoformat()}`",
        "",
        "| Run | N | Avg Words | Weighted Slop/1k ↓ | Strong/1k ↓ | Bold Bullets ↓ | Wrap-Up % ↓ | Sycophantic % ↓ | Em-Dash/1k | Distinct-2 ↑ | Sanity % ↑ |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summary_rows:
        sanity_str = f"{row['sanity_pass_pct']:.1f}%" if row.get("sanity_pass_pct") is not None else "—"
        md_lines.append(
            f"| `{row['label']}` | {row['count']} | {row['avg_words']} | "
            f"{row['weighted_slop_per_1k']} | {row['slop_per_1k_words']} | "
            f"{row['avg_bold_bullets']} | {row['pct_wrapup_ending']}% | "
            f"{row['pct_sycophantic_opener']}% | {row['em_dash_per_1k_words']} | "
            f"{row['avg_distinct_2']:.4f} | {sanity_str} |"
        )
    table_path = out_dir / "summary_table.md"
    table_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # Generate blind A/B side-by-side sheets (Base vs. each LoRA run on up to 30 unseen prompts)
    if "base" in by_label_rows:
        base_map = {r["id"]: r for r in by_label_rows["base"] if r.get("kind") != "sanity"}
        rng = random.Random(seed)
        for label, rows in by_label_rows.items():
            if label == "base":
                continue
            cand_map = {r["id"]: r for r in rows if r.get("kind") != "sanity"}
            shared_ids = [pid for pid in base_map if pid in cand_map][:30]
            ab_lines = [
                f"# Blind A/B Prose Comparison: `base` vs `{label}`",
                "",
                "Read both responses per prompt and note your preference before opening the key at the bottom.",
                "",
            ]
            answer_key: list[str] = []
            for idx, pid in enumerate(shared_ids, 1):
                b_txt = base_map[pid]["response"]
                c_txt = cand_map[pid]["response"]
                swap = rng.random() < 0.5
                a_txt, b_show = (c_txt, b_txt) if swap else (b_txt, c_txt)
                a_who, b_who = (label, "base") if swap else ("base", label)
                answer_key.append(f"- **#{idx} (`{pid}`):** A = `{a_who}`, B = `{b_who}`")

                ab_lines.extend(
                    [
                        f"## #{idx} — `{pid}`",
                        f"**Prompt:** {base_map[pid]['prompt']}",
                        "",
                        "### Option A",
                        a_txt,
                        "",
                        "### Option B",
                        b_show,
                        "",
                        "---",
                        "",
                    ]
                )
            ab_lines.extend(
                [
                    "<details>",
                    "<summary>Reveal Answer Key</summary>",
                    "",
                    *answer_key,
                    "",
                    "</details>",
                ]
            )
            (out_dir / f"blind_ab_{label}.md").write_text("\n".join(ab_lines) + "\n", encoding="utf-8")

    summary_json = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "runs": summary_rows,
    }
    (out_dir / "eval_summary.json").write_text(json.dumps(summary_json, indent=2) + "\n", encoding="utf-8")
    print("\n" + "\n".join(md_lines), flush=True)
    return summary_json


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Steps 1 & 7: Automated anti-slop, lexical diversity, sanity-check, and blind A/B eval."
    )
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL, help="Base HuggingFace model ID")
    parser.add_argument("--adapters", type=Path, nargs="*", default=[], help="LoRA checkpoint directories to compare against base")
    parser.add_argument("--baseline-only", action="store_true", help="Step 1: evaluate base model only")
    parser.add_argument("--score-only", action="store_true", help="CPU-only: rebuild summary table & blind A/B sheets from existing generations")
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_EVAL_OUT)
    parser.add_argument("--include-dpo-eval", type=int, default=30, help="Also evaluate N held-out prompts from dpo_eval.jsonl if present")
    parser.add_argument("--limit-unseen", type=int, default=50, help="Number of unseen prompts to run (max 50)")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-tokens", type=int, default=700)
    parser.add_argument("--tp-size", type=int, default=1)
    parser.add_argument("--gpu-mem", type=float, default=0.88)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--enable-thinking",
        action="store_true",
        help="Enable Qwen3/3.5 <think> mode during eval (default: False for direct prose)",
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    if not args.score_only:
        writing_items = [
            {**item, "kind": "unseen"} for item in UNSEEN_WRITING_PROMPTS[: args.limit_unseen]
        ]
        dpo_eval_path = args.dataset_dir / "dpo_eval.jsonl"
        if args.include_dpo_eval > 0 and dpo_eval_path.exists():
            dpo_eval_rows = _read_jsonl(dpo_eval_path)[: args.include_dpo_eval]
            for r in dpo_eval_rows:
                writing_items.append(
                    {
                        "id": f"heldout_{r.get('chunk_id', 'x')}",
                        "kind": "heldout_blog",
                        "topic": r.get("category", "general"),
                        "prompt": r["prompt"],
                    }
                )

        adapters = [] if args.baseline_only else list(args.adapters)
        run_vllm_eval(
            base_model=args.model,
            adapter_dirs=adapters,
            writing_items=writing_items,
            sanity_items=SANITY_CHECKS,
            out_dir=args.out_dir,
            temperature=args.temperature,
            top_p=args.top_p,
            max_tokens=args.max_tokens,
            tp_size=args.tp_size,
            gpu_mem=args.gpu_mem,
            max_model_len=args.max_model_len,
            seed=args.seed,
            enable_thinking=args.enable_thinking,
        )

    build_reports(args.out_dir, args.dataset_dir, seed=args.seed)


if __name__ == "__main__":
    main()
