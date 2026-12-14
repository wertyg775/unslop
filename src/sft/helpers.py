"""Shared paths and helpers for voice SFT."""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = ROOT / "dataset"
PROMPTS_DIR = DATASET_DIR / "prompts_v2"
CKPT_DIR = ROOT / "checkpoints"
SFT_EVAL_DIR = ROOT / "eval_results" / "sft"
DEFAULT_MODEL = "Qwen/Qwen3.5-4B"

# Text-backbone linear layers of Qwen3.5 (full attention + MLP + Gated DeltaNet linear attention).
# Verified 2026-12-14: vLLM applies adapters on all of these identically to HF (colab_runs/lora_check/).
LORA_TARGETS = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
    "in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj",
]
_SKIP_MODULES = ("visual", "vision_tower", "vision_model", "lm_head")

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", re.S)


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_pairs(path: Path) -> list[dict]:
    """prompts_v2 rows, minus any whose human text still carries scrape boilerplate (related-post footers,
    newsletter sign-offs): their prompts may ask for that boilerplate, so the whole row is dropped."""
    from scraper.cleaner import strip_trailing_boilerplate

    rows = read_jsonl(path)
    kept = [r for r in rows if strip_trailing_boilerplate(r["chosen"]) == r["chosen"].rstrip()]
    if len(kept) != len(rows):
        print(f"[sft] {path.name}: dropped {len(rows) - len(kept)} rows with scrape boilerplate", flush=True)
    return kept


def format_prompt(tokenizer, prompt: str) -> str:
    """Exactly the inference-time prompt: chat template + generation prompt, thinking disabled.

    Training uses this same string as the (masked) prefix, so train and inference see identical context,
    including Qwen3.5's empty `<think>\\n\\n</think>\\n\\n` block.
    """
    conv = [{"role": "user", "content": prompt}]
    try:
        return tokenizer.apply_chat_template(conv, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tokenizer.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)


def strip_thinking(text: str) -> str:
    text = _THINK_BLOCK_RE.sub("", text)
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    return text.strip()


def resolve_lora_targets(model) -> list[str]:
    present = set()
    for name, _ in model.named_modules():
        if any(s in name for s in _SKIP_MODULES):
            continue
        leaf = name.rsplit(".", 1)[-1]
        if leaf in LORA_TARGETS:
            present.add(leaf)
    return [m for m in LORA_TARGETS if m in present]
