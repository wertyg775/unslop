"""Steps 2-4: Reverse-prompt synthesis, on-policy rejected generation, and Stage-3 pair filtering.

Usage examples (on the RTX PRO 6000 machine):
  # Full pipeline (Steps 2 -> 3 -> 4) using vLLM locally
  uv run generate-pairs --model Qwen/Qwen3.5-4B

  # Run Steps 3 -> 4 using pre-synthesized prompts under dataset/prompts/
  uv run generate-pairs --stage rejected --model Qwen/Qwen3.5-4B
  uv run generate-pairs --stage filter

  # Smoke test on 30 train / 10 eval chunks first
  uv run generate-pairs --model Qwen/Qwen3.5-4B --limit-train 30 --limit-eval 10
"""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

from data.prose_metrics import ngram_jaccard, score_prose, summarize_metrics

DEFAULT_DATASET_DIR = Path(__file__).resolve().parents[2] / "dataset"
DEFAULT_MODEL = "Qwen/Qwen3.5-4B"

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", re.S)


def _strip_thinking(text: str) -> str:
    """Strip any residual <think>...</think> reasoning block from Qwen3/3.5 outputs."""
    text = _THINK_BLOCK_RE.sub("", text)
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    return text.strip()


def _apply_chat_template_safe(tokenizer, conv: list[dict[str, str]], enable_thinking: bool = False) -> str:
    """Format a chat conversation, passing enable_thinking when the tokenizer supports it."""
    template_kwargs: dict = {"tokenize": False, "add_generation_prompt": True}
    try:
        return tokenizer.apply_chat_template(conv, enable_thinking=enable_thinking, **template_kwargs)
    except TypeError:
        pass
    except Exception:
        if len(conv) >= 2 and conv[0]["role"] == "system":
            merged = [{"role": "user", "content": f"{conv[0]['content']}\n\n{conv[1]['content']}"}]
            try:
                return tokenizer.apply_chat_template(merged, enable_thinking=enable_thinking, **template_kwargs)
            except TypeError:
                return tokenizer.apply_chat_template(merged, **template_kwargs)
        raise

    # Fallback for tokenizers without an `enable_thinking` parameter
    try:
        return tokenizer.apply_chat_template(conv, **template_kwargs)
    except Exception:
        if len(conv) >= 2 and conv[0]["role"] == "system":
            merged = [{"role": "user", "content": f"{conv[0]['content']}\n\n{conv[1]['content']}"}]
            return tokenizer.apply_chat_template(merged, **template_kwargs)
        raise

REVERSE_PROMPT_SYSTEM = (
    "You create realistic user prompts for training a writing model. "
    "Given a passage from an essay or engineering post, write the user prompt that asks "
    "a writer to produce a piece covering the same topic, core argument, and key concrete points. "
    "Rules:\n"
    "1. Include the approximate target word count provided.\n"
    "2. List 3-5 concise bullet points of the key facts, claims, or examples argued in the passage "
    "so another writer covers the exact same substance.\n"
    "3. Do NOT quote or copy distinctive sentences from the passage.\n"
    "4. Do NOT mention the original author, blog name, or say 'rewrite this passage'.\n"
    "5. Output ONLY the user prompt itself with no preamble or labels."
)


def _round_words(n: int) -> int:
    return max(200, int(round(n / 50.0) * 50))


def _make_reverse_prompt_messages(chunk: dict) -> list[dict[str, str]]:
    target_w = _round_words(chunk["word_count"])
    domain = "technical engineering post" if chunk.get("category") == "engineering" else "analytical essay"
    user_msg = (
        f"Genre: {domain}\n"
        f"Target length: ~{target_w} words\n"
        f"Topic hint: {chunk.get('title', 'General')}\n\n"
        f"Passage:\n{chunk['text']}\n\n"
        "Write the user prompt now."
    )
    return [
        {"role": "system", "content": REVERSE_PROMPT_SYSTEM},
        {"role": "user", "content": user_msg},
    ]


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


def _clean_synthesized_prompt(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^(?:User\s*Prompt|Prompt)\s*:\s*", "", text, flags=re.I)
    if text.startswith('"') and text.endswith('"') and len(text) > 20:
        text = text[1:-1].strip()
    return text


def _generate_vllm_chat(
    model_name: str,
    conversations: list[list[dict[str, str]]],
    temperature: float,
    top_p: float,
    max_tokens: int,
    tensor_parallel_size: int = 1,
    gpu_memory_utilization: float = 0.88,
    max_model_len: int = 4096,
    seed: int = 42,
    enable_thinking: bool = False,
) -> list[str]:
    """Batch-generate chat completions with vLLM (imported lazily so CPU stages work without vLLM)."""
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    formatted_prompts = [
        _apply_chat_template_safe(tokenizer, conv, enable_thinking=enable_thinking)
        for conv in conversations
    ]

    llm = LLM(
        model=model_name,
        dtype="bfloat16",
        tensor_parallel_size=tensor_parallel_size,
        gpu_memory_utilization=gpu_memory_utilization,
        max_model_len=max_model_len,
    )
    params = SamplingParams(
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        seed=seed,
    )
    outputs = llm.generate(formatted_prompts, params)
    results = [
        _strip_thinking(out.outputs[0].text) if out.outputs else ""
        for out in outputs
    ]

    # Release GPU memory before loading another model in the next stage
    del llm
    try:
        import gc
        import torch

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    return results


def _generate_openai_chat(
    model_name: str,
    conversations: list[list[dict[str, str]]],
    temperature: float,
    max_tokens: int,
    base_url: str,
    api_key: str,
    concurrency: int = 16,
) -> list[str]:
    """Concurrent OpenAI-compatible chat completion caller for reverse-prompting via API."""
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    def _call_one(idx: int, msgs: list[dict[str, str]]) -> tuple[int, str]:
        payload = {
            "model": model_name,
            "messages": msgs,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        r = requests.post(url, headers=headers, json=payload, timeout=60)
        r.raise_for_status()
        data = r.json()
        return idx, data["choices"][0]["message"]["content"].strip()

    results = [""] * len(conversations)
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futs = [pool.submit(_call_one, i, c) for i, c in enumerate(conversations)]
        done = 0
        for fut in as_completed(futs):
            idx, text = fut.result()
            results[idx] = text
            done += 1
            if done % 100 == 0 or done == len(conversations):
                print(f"[openai-prompt] {done}/{len(conversations)}", flush=True)
    return results


def step_reverse_prompts(
    dataset_dir: Path,
    prompt_model: str,
    backend: str,
    limit_train: int | None,
    limit_eval: int | None,
    tp_size: int,
    gpu_mem: float,
    max_model_len: int,
    seed: int,
) -> None:
    """Step 2: Synthesize fact-aligned user prompts from train.jsonl and eval.jsonl.
       Ideally use frontier models to get most accurate prompts.
    """
    prompts_dir = dataset_dir / "prompts"
    splits = [
        ("train", dataset_dir / "train.jsonl", prompts_dir / "train.jsonl", limit_train),
        ("eval", dataset_dir / "eval.jsonl", prompts_dir / "eval.jsonl", limit_eval),
    ]

    all_pending: list[tuple[str, dict]] = []
    existing_by_split: dict[str, dict[str, dict]] = {}

    for split_name, in_path, out_path, limit in splits:
        chunks = _read_jsonl(in_path)
        if limit is not None:
            chunks = chunks[:limit]
        existing = {r["chunk_id"]: r for r in _read_jsonl(out_path)}
        existing_by_split[split_name] = existing
        for c in chunks:
            if c["chunk_id"] not in existing:
                all_pending.append((split_name, c))

    if all_pending:
        print(f"[Step 2] Reverse-prompting {len(all_pending)} chunks with {prompt_model} ({backend})...", flush=True)
        convs = [_make_reverse_prompt_messages(c) for _, c in all_pending]
        if backend == "vllm":
            generated = _generate_vllm_chat(
                model_name=prompt_model,
                conversations=convs,
                temperature=0.3,
                top_p=0.95,
                max_tokens=320,
                tensor_parallel_size=tp_size,
                gpu_memory_utilization=gpu_mem,
                max_model_len=max_model_len,
                seed=seed,
            )
        else:
            api_key = os.environ.get("OPENAI_API_KEY", "")
            base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
            if not api_key:
                raise RuntimeError("OPENAI_API_KEY must be set when using --prompt-backend openai")
            generated = _generate_openai_chat(
                model_name=prompt_model,
                conversations=convs,
                temperature=0.3,
                max_tokens=320,
                base_url=base_url,
                api_key=api_key,
            )

        for (split_name, chunk), raw_prompt in zip(all_pending, generated):
            prompt_clean = _clean_synthesized_prompt(raw_prompt)
            existing_by_split[split_name][chunk["chunk_id"]] = {
                "chunk_id": chunk["chunk_id"],
                "doc_id": chunk["doc_id"],
                "source_id": chunk["source_id"],
                "author": chunk["author"],
                "category": chunk["category"],
                "title": chunk["title"],
                "split": split_name,
                "target_words": _round_words(chunk["word_count"]),
                "prompt": prompt_clean,
                "chosen": chunk["text"],
            }
    else:
        print("[Step 2] All prompts already synthesized (cached).", flush=True)

    for split_name, in_path, out_path, limit in splits:
        chunks = _read_jsonl(in_path)
        if limit is not None:
            chunks = chunks[:limit]
        ordered = [
            existing_by_split[split_name][c["chunk_id"]]
            for c in chunks
            if c["chunk_id"] in existing_by_split[split_name]
        ]
        _write_jsonl(out_path, ordered)
        print(f"[Step 2] Wrote {len(ordered)} prompts -> {out_path}", flush=True)


def step_generate_rejected(
    dataset_dir: Path,
    target_model: str,
    temperature: float,
    top_p: float,
    max_tokens: int,
    tp_size: int,
    gpu_mem: float,
    max_model_len: int,
    seed: int,
    enable_thinking: bool = False,
) -> None:
    """Step 3: Generate natural on-policy `rejected` completions from the target base model."""
    prompts_dir = dataset_dir / "prompts"
    splits = [
        ("train", prompts_dir / "train.jsonl", dataset_dir / "raw_dpo_train.jsonl"),
        ("eval", prompts_dir / "eval.jsonl", dataset_dir / "raw_dpo_eval.jsonl"),
    ]

    all_pending: list[tuple[str, dict]] = []
    existing_by_split: dict[str, dict[str, dict]] = {}

    for split_name, in_path, out_path in splits:
        rows = _read_jsonl(in_path)
        existing = {r["chunk_id"]: r for r in _read_jsonl(out_path)}
        existing_by_split[split_name] = existing
        for r in rows:
            if r["chunk_id"] not in existing and r.get("prompt"):
                all_pending.append((split_name, r))

    if all_pending:
        print(
            f"[Step 3] Generating {len(all_pending)} on-policy rejected completions from {target_model}...",
            flush=True,
        )
        convs = [[{"role": "user", "content": r["prompt"]}] for _, r in all_pending]
        generated = _generate_vllm_chat(
            model_name=target_model,
            conversations=convs,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            tensor_parallel_size=tp_size,
            gpu_memory_utilization=gpu_mem,
            max_model_len=max_model_len,
            seed=seed,
            enable_thinking=enable_thinking,
        )
        for (split_name, row), rej in zip(all_pending, generated):
            rec = dict(row)
            rec["rejected"] = rej
            rec["rejected_model"] = target_model
            existing_by_split[split_name][row["chunk_id"]] = rec
    else:
        print("[Step 3] All rejected completions already generated (cached).", flush=True)

    for split_name, in_path, out_path in splits:
        rows = _read_jsonl(in_path)
        ordered = [
            existing_by_split[split_name][r["chunk_id"]]
            for r in rows
            if r["chunk_id"] in existing_by_split[split_name]
        ]
        _write_jsonl(out_path, ordered)
        print(f"[Step 3] Wrote {len(ordered)} raw pairs -> {out_path}", flush=True)


def filter_pair(
    row: dict,
    min_len_ratio: float = 0.75,
    max_len_ratio: float = 1.35,
    max_jaccard: float = 0.55,
    strict_contrast: bool = False,
) -> tuple[bool, str | None, dict]:
    """Apply Stage-3 quality gates to a single (prompt, chosen, rejected) triple."""
    prompt = (row.get("prompt") or "").strip()
    chosen = (row.get("chosen") or "").strip()
    rejected = (row.get("rejected") or "").strip()

    if len(prompt.split()) < 15:
        return False, "bad_prompt", {}
    if not chosen or len(rejected.split()) < 40:
        return False, "empty_or_truncated_rejected", {}

    cm = score_prose(chosen)
    rm = score_prose(rejected)

    if rm.has_hard_refusal:
        return False, "hard_refusal", {}
    if rm.is_repetitive:
        return False, "repetition_loop", {}

    len_ratio = rm.word_count / max(cm.word_count, 1)
    if len_ratio < min_len_ratio:
        return False, "rejected_too_short", {}
    if len_ratio > max_len_ratio:
        return False, "rejected_too_long", {}

    if cm.strong_slop_hits > rm.strong_slop_hits:
        return False, "chosen_sloppier_than_rejected", {}

    sim = ngram_jaccard(chosen, rejected, n=5)
    if sim >= max_jaccard:
        return False, "too_similar", {}

    if strict_contrast:
        # Require at least one measurable anti-slop signal in rejected vs chosen
        has_signal = (
            rm.strong_slop_hits > cm.strong_slop_hits
            or (rm.weighted_slop_per_1k - cm.weighted_slop_per_1k) >= 3.0
            or rm.has_sycophantic_opener
            or (rm.has_wrapup_ending and not cm.has_wrapup_ending)
            or (rm.bold_lead_bullets - cm.bold_lead_bullets) >= 2
            or (rm.bullet_line_ratio - cm.bullet_line_ratio) >= 0.15
            or (rm.header_count - cm.header_count) >= 2
            or (rm.em_dash_per_1k - cm.em_dash_per_1k) >= 3.0
        )
        if not has_signal:
            return False, "low_style_contrast", {}

    enriched = {
        "prompt": prompt,
        "chosen": chosen,
        "rejected": rejected,
        "chunk_id": row.get("chunk_id"),
        "doc_id": row.get("doc_id"),
        "source_id": row.get("source_id"),
        "author": row.get("author"),
        "category": row.get("category"),
        "title": row.get("title"),
        "rejected_model": row.get("rejected_model"),
        "length_ratio": round(len_ratio, 3),
        "jaccard_5gram": round(sim, 4),
        "chosen_metrics": cm.to_dict(),
        "rejected_metrics": rm.to_dict(),
    }
    return True, None, enriched


def step_filter_pairs(
    dataset_dir: Path,
    min_len_ratio: float = 0.75,
    max_len_ratio: float = 1.35,
    max_jaccard: float = 0.55,
    strict_contrast: bool = False,
) -> dict:
    """Step 4: Run Stage-3 filtering on raw_dpo_{train,eval}.jsonl -> dpo_{train,eval}.jsonl."""
    report: dict = {"splits": {}}

    for split_name in ("train", "eval"):
        in_path = dataset_dir / f"raw_dpo_{split_name}.jsonl"
        out_path = dataset_dir / f"dpo_{split_name}.jsonl"
        raw_rows = _read_jsonl(in_path)
        rejects: Counter[str] = Counter()
        kept: list[dict] = []
        chosen_ms = []
        rejected_ms = []

        for r in raw_rows:
            ok, reason, enriched = filter_pair(
                r,
                min_len_ratio=min_len_ratio,
                max_len_ratio=max_len_ratio,
                max_jaccard=max_jaccard,
                strict_contrast=strict_contrast,
            )
            if not ok:
                rejects[reason or "unknown"] += 1
                continue
            kept.append(enriched)
            chosen_ms.append(score_prose(enriched["chosen"]))
            rejected_ms.append(score_prose(enriched["rejected"]))

        _write_jsonl(out_path, kept)
        split_rep = {
            "raw_count": len(raw_rows),
            "kept_count": len(kept),
            "keep_rate": round(len(kept) / max(len(raw_rows), 1), 4),
            "rejections": dict(rejects),
            "chosen_summary": summarize_metrics(chosen_ms),
            "rejected_summary": summarize_metrics(rejected_ms),
        }
        report["splits"][split_name] = split_rep
        print(
            f"[Step 4] {split_name}: kept {len(kept)}/{len(raw_rows)} "
            f"({split_rep['keep_rate']*100:.1f}%) -> {out_path} | rejects={dict(rejects)}",
            flush=True,
        )

    rep_path = dataset_dir / "dpo_pairs_report.json"
    rep_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[Step 4] Report written -> {rep_path}", flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Steps 2-4: Reverse-prompting, on-policy rejected generation, and Stage-3 pair filtering."
    )
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument(
        "--stage",
        choices=("all", "prompts", "rejected", "filter"),
        default="all",
        help="Which stage(s) to run (default: all)",
    )
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL, help="Target base model for on-policy rejected generation")
    parser.add_argument(
        "--prompt-model",
        type=str,
        default=None,
        help="Model for reverse-prompting (defaults to --model)",
    )
    parser.add_argument("--prompt-backend", choices=("vllm", "openai"), default="vllm")
    parser.add_argument("--temperature", type=float, default=0.75)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--tp-size", type=int, default=1)
    parser.add_argument("--gpu-mem", type=float, default=0.88)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--min-len-ratio", type=float, default=0.75)
    parser.add_argument("--max-len-ratio", type=float, default=1.35)
    parser.add_argument("--max-jaccard", type=float, default=0.55)
    parser.add_argument("--strict-contrast", action="store_true", help="Drop pairs without an explicit stylistic contrast signal")
    parser.add_argument("--limit-train", type=int, default=None, help="Cap train chunks (for smoke tests)")
    parser.add_argument("--limit-eval", type=int, default=None, help="Cap eval chunks (for smoke tests)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--enable-thinking",
        action="store_true",
        help="Enable Qwen3/3.5 <think> mode during generation (default: False for direct prose)",
    )
    args = parser.parse_args()

    prompt_model = args.prompt_model or args.model

    if args.stage in ("all", "prompts"):
        step_reverse_prompts(
            dataset_dir=args.dataset_dir,
            prompt_model=prompt_model,
            backend=args.prompt_backend,
            limit_train=args.limit_train,
            limit_eval=args.limit_eval,
            tp_size=args.tp_size,
            gpu_mem=args.gpu_mem,
            max_model_len=args.max_model_len,
            seed=args.seed,
            enable_thinking=args.enable_thinking,
        )

    if args.stage in ("all", "rejected"):
        step_generate_rejected(
            dataset_dir=args.dataset_dir,
            target_model=args.model,
            temperature=args.temperature,
            top_p=args.top_p,
            max_tokens=args.max_tokens,
            tp_size=args.tp_size,
            gpu_mem=args.gpu_mem,
            max_model_len=args.max_model_len,
            seed=args.seed,
            enable_thinking=args.enable_thinking,
        )

    if args.stage in ("all", "filter"):
        step_filter_pairs(
            dataset_dir=args.dataset_dir,
            min_len_ratio=args.min_len_ratio,
            max_len_ratio=args.max_len_ratio,
            max_jaccard=args.max_jaccard,
            strict_contrast=args.strict_contrast,
        )


if __name__ == "__main__":
    main()
