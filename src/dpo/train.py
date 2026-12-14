"""Steps 5-6: TRL BF16 LoRA DPO training (with optional SFT warm-start and adapter merging).

Usage examples (on the RTX PRO 6000 96GB machine):
  # 1) 2-minute smoke test on 100 pairs
  uv run train-dpo --model Qwen/Qwen3.5-4B --smoke-test

  # 2) Run 1 (baseline recipe: 1 epoch, beta=0.1, lr=1e-5, r=32)
  uv run train-dpo --model Qwen/Qwen3.5-4B --run-name qwen35_4b_b010_lr1e5 --beta 0.1 --lr 1e-5 --r 32

  # 3) Sweep beta=0.05 vs 0.25 or add a 0.5-epoch SFT warm-start
  uv run train-dpo --model Qwen/Qwen3.5-4B --run-name qwen35_4b_b005_lr1e5 --beta 0.05 --lr 1e-5 --r 32
  uv run train-dpo --model Qwen/Qwen3.5-4B --run-name qwen35_4b_sft05_b010 --sft-warmup-epochs 0.5 --beta 0.1

  # 4) Merge winning LoRA adapter into standalone BF16 weights
  uv run train-dpo --merge-adapter checkpoints/qwen35_4b_b010_lr1e5 --merge-output checkpoints/qwen35_4b_deslop_merged
"""

from __future__ import annotations

import argparse
import importlib.util
import inspect
import json
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_DATASET_DIR = Path(__file__).resolve().parents[2] / "dataset"
DEFAULT_CKPT_DIR = Path(__file__).resolve().parents[2] / "checkpoints"
DEFAULT_MODEL = "Qwen/Qwen3.5-4B"

# Standard transformer attention + MLP projections
ATTN_MLP_TARGETS = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]

# Additional Gated DeltaNet linear-attention projections used by Qwen3.5 hybrid layers
GDN_LINEAR_TARGETS = [
    "in_proj_qkv",
    "in_proj_z",
    "in_proj_a",
    "in_proj_b",
    "out_proj",
]

ALL_TEXT_LINEAR_CANDIDATES = ATTN_MLP_TARGETS + GDN_LINEAR_TARGETS


def _load_model_for_text(model_name: str, attn_impl: str | None = None):
    """Load a causal LM or native multimodal model (such as Qwen3.5) in BF16 for text training."""
    import torch
    from transformers import AutoModelForCausalLM

    kwargs: dict = {"torch_dtype": torch.bfloat16, "device_map": "auto"}
    if attn_impl is not None:
        kwargs["attn_implementation"] = attn_impl
    try:
        return AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    except ValueError:
        from transformers import AutoModelForImageTextToText

        return AutoModelForImageTextToText.from_pretrained(model_name, **kwargs)


def _resolve_lora_targets(model, mode: str) -> list[str]:
    """Select text-backbone linear modules (skipping vision encoder and lm_head)."""
    candidates = ATTN_MLP_TARGETS if mode == "attn-mlp" else ALL_TEXT_LINEAR_CANDIDATES
    present: set[str] = set()
    for name, _ in model.named_modules():
        if any(skip in name for skip in ("visual", "vision_tower", "vision_model", "lm_head")):
            continue
        leaf = name.rsplit(".", 1)[-1]
        if leaf in candidates:
            present.add(leaf)
    resolved = [m for m in candidates if m in present]
    return resolved or list(ATTN_MLP_TARGETS)


def _format_user_prompt(tokenizer, prompt_text: str, enable_thinking: bool = False) -> str:
    conv = [{"role": "user", "content": prompt_text}]
    try:
        return tokenizer.apply_chat_template(
            conv, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
        )
    except TypeError:
        return tokenizer.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)


def _pick_attn_impl(preference: str) -> str:
    if preference != "auto":
        return preference
    if importlib.util.find_spec("flash_attn") is not None:
        return "flash_attention_2"
    return "sdpa"


def _load_jsonl(path: Path, limit: int | None = None) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Missing dataset file: {path}. Run `uv run generate-pairs` first.")
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rows.append(json.loads(line))
            if limit is not None and len(rows) >= limit:
                break
    return rows


def _to_dpo_rows(rows: list[dict], tokenizer, enable_thinking: bool, use_chat_template_kwargs: bool) -> list[dict]:
    """Build TRL DPO dataset rows with consistent thinking-mode template formatting."""
    if use_chat_template_kwargs:
        return [
            {
                "prompt": [{"role": "user", "content": r["prompt"]}],
                "chosen": [{"role": "assistant", "content": r["chosen"]}],
                "rejected": [{"role": "assistant", "content": r["rejected"]}],
            }
            for r in rows
        ]
    eos = tokenizer.eos_token or ""
    return [
        {
            "prompt": _format_user_prompt(tokenizer, r["prompt"], enable_thinking=enable_thinking),
            "chosen": r["chosen"] + eos,
            "rejected": r["rejected"] + eos,
        }
        for r in rows
    ]


def _to_sft_rows(rows: list[dict], tokenizer, enable_thinking: bool, use_chat_template_kwargs: bool) -> list[dict]:
    if use_chat_template_kwargs:
        return [
            {
                "messages": [
                    {"role": "user", "content": r["prompt"]},
                    {"role": "assistant", "content": r["chosen"]},
                ]
            }
            for r in rows
        ]
    eos = tokenizer.eos_token or ""
    return [
        {
            "text": _format_user_prompt(tokenizer, r["prompt"], enable_thinking=enable_thinking)
            + r["chosen"]
            + eos
        }
        for r in rows
    ]


def _warmup_kwarg(config_cls, ratio: float) -> dict:
    """transformers >= 5 removed warmup_ratio; warmup_steps takes a float in [0, 1) as a ratio instead."""
    if "warmup_ratio" in inspect.signature(config_cls.__init__).parameters:
        return {"warmup_ratio": ratio}
    return {"warmup_steps": ratio}


def merge_lora_adapter(adapter_dir: Path, output_dir: Path, base_model: str | None = None) -> None:
    """Merge a trained LoRA adapter into standalone BF16 weights for vLLM/GGUF serving."""
    from peft import PeftModel
    from transformers import AutoTokenizer

    run_cfg_path = adapter_dir / "run_config.json"
    if base_model is None and run_cfg_path.exists():
        run_cfg = json.loads(run_cfg_path.read_text(encoding="utf-8"))
        base_model = run_cfg.get("adapter_base") or run_cfg.get("model")
    if base_model is None:
        adapter_cfg = adapter_dir / "adapter_config.json"
        if adapter_cfg.exists():
            base_model = json.loads(adapter_cfg.read_text(encoding="utf-8")).get("base_model_name_or_path")
    if not base_model:
        raise ValueError("Could not infer base model; pass --model explicitly.")

    print(f"[Merge] Loading base={base_model} + adapter={adapter_dir}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(adapter_dir)
    model = _load_model_for_text(base_model)
    model = PeftModel.from_pretrained(model, str(adapter_dir))
    merged = model.merge_and_unload()

    output_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(output_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(output_dir))
    print(f"[Merge] Saved merged BF16 model -> {output_dir}", flush=True)


def run_training(args: argparse.Namespace) -> Path:
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoTokenizer
    from trl import DPOConfig, DPOTrainer

    train_path = args.dataset_dir / "dpo_train.jsonl"
    eval_path = args.dataset_dir / "dpo_eval.jsonl"

    train_limit = 100 if args.smoke_test else args.limit_train
    eval_limit = 32 if args.smoke_test else args.limit_eval

    raw_train = _load_jsonl(train_path, limit=train_limit)
    raw_eval = _load_jsonl(eval_path, limit=eval_limit) if eval_path.exists() else []
    print(f"[Train] Loaded {len(raw_train)} train pairs, {len(raw_eval)} eval pairs.", flush=True)

    run_name = args.run_name
    if not run_name:
        short_model = args.model.split("/")[-1].lower().replace(".", "")
        tag = "smoke" if args.smoke_test else f"b{args.beta:g}_lr{args.lr:g}_r{args.r}"
        if args.sft_warmup_epochs > 0:
            tag = f"sft{args.sft_warmup_epochs:g}_{tag}"
        run_name = f"{short_model}_{tag}"

    out_dir = args.output_root / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    attn_impl = _pick_attn_impl(args.attn_impl)
    lora_alpha = args.alpha if args.alpha is not None else args.r * 2
    print(
        f"[Train] model={args.model} | attn={attn_impl} | BF16 LoRA r={args.r} alpha={lora_alpha} "
        f"| beta={args.beta} lr={args.lr} epochs={args.epochs} -> {out_dir}",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = _load_model_for_text(args.model, attn_impl=attn_impl)
    model.config.use_cache = False

    target_modules = _resolve_lora_targets(model, args.target_modules)
    print(f"[Train] LoRA target_modules ({args.target_modules}): {target_modules}", flush=True)

    peft_config = LoraConfig(
        r=args.r,
        lora_alpha=lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules,
    )

    # Optional Step-6 comparison: brief SFT warm-start before DPO
    if args.sft_warmup_epochs > 0:
        from peft import get_peft_model
        from trl import SFTConfig, SFTTrainer

        print(f"[Train] Running SFT warm-start for {args.sft_warmup_epochs} epochs...", flush=True)
        sft_supports_ctk = "chat_template_kwargs" in inspect.signature(SFTConfig.__init__).parameters
        sft_ds = Dataset.from_list(
            _to_sft_rows(raw_train, tokenizer, args.enable_thinking, sft_supports_ctk)
        )
        sft_model = get_peft_model(model, peft_config)
        sft_extra = {"chat_template_kwargs": {"enable_thinking": args.enable_thinking}} if sft_supports_ctk else {}
        sft_cfg = SFTConfig(
            output_dir=str(out_dir / "sft_warmup"),
            num_train_epochs=args.sft_warmup_epochs,
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            learning_rate=args.sft_lr,
            lr_scheduler_type="cosine",
            **_warmup_kwarg(SFTConfig, 0.1),
            bf16=True,
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            max_length=args.max_length,
            logging_steps=5 if args.smoke_test else 10,
            save_strategy="no",
            report_to="none",
            seed=args.seed,
            **sft_extra,
        )
        sft_trainer = SFTTrainer(
            model=sft_model,
            args=sft_cfg,
            train_dataset=sft_ds,
            processing_class=tokenizer,
        )
        sft_trainer.train()
        # Merge SFT warm-start into base weights cleanly, then attach fresh DPO LoRA
        model = sft_trainer.model.merge_and_unload()
        model.config.use_cache = False
        del sft_trainer
        # The DPO adapter below is trained on top of these SFT-merged weights, so it is only valid
        # applied to them: persist them (eval with --model <run>/sft_base --adapters <run>).
        sft_base_dir = out_dir / "sft_base"
        model.save_pretrained(str(sft_base_dir), safe_serialization=True)
        tokenizer.save_pretrained(str(sft_base_dir))
        print(f"[Train] Saved SFT-merged base -> {sft_base_dir}", flush=True)

    dpo_supports_ctk = "chat_template_kwargs" in inspect.signature(DPOConfig.__init__).parameters
    train_ds = Dataset.from_list(
        _to_dpo_rows(raw_train, tokenizer, args.enable_thinking, dpo_supports_ctk)
    )
    eval_ds = (
        Dataset.from_list(_to_dpo_rows(raw_eval, tokenizer, args.enable_thinking, dpo_supports_ctk))
        if raw_eval
        else None
    )
    dpo_extra = {"chat_template_kwargs": {"enable_thinking": args.enable_thinking}} if dpo_supports_ctk else {}
    # TRL >= 1.x dropped max_prompt_length (prompts are truncated only via max_length)
    if "max_prompt_length" in inspect.signature(DPOConfig.__init__).parameters:
        dpo_extra["max_prompt_length"] = args.max_prompt_length

    dpo_cfg = DPOConfig(
        output_dir=str(out_dir),
        beta=args.beta,
        loss_type=args.loss_type,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        **_warmup_kwarg(DPOConfig, args.warmup_ratio),
        weight_decay=args.weight_decay,
        max_grad_norm=1.0,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        max_length=args.max_length,
        logging_steps=5 if args.smoke_test else 10,
        eval_strategy="steps" if eval_ds is not None else "no",
        eval_steps=10 if args.smoke_test else 25,
        save_strategy="no" if args.smoke_test else "epoch",
        report_to=args.report_to,
        run_name=run_name,
        seed=args.seed,
        remove_unused_columns=False,
        **dpo_extra,
    )

    trainer = DPOTrainer(
        model=model,
        ref_model=None,  # TRL disables LoRA adapter to compute exact reference logprobs with 0 extra VRAM
        args=dpo_cfg,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        processing_class=tokenizer,
        peft_config=peft_config,
    )

    eval_on_start_metrics = trainer.evaluate() if eval_ds is not None else {}
    if eval_on_start_metrics:
        print(f"[Train] Epoch 0 baseline eval: {json.dumps(eval_on_start_metrics)}", flush=True)

    train_result = trainer.train()
    eval_metrics = trainer.evaluate() if eval_ds is not None else {}

    trainer.save_model(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))

    # Persist full step/epoch trajectory (loss, rewards/chosen, rewards/rejected, margins, accuracies, logps)
    log_history = list(trainer.state.log_history)
    (out_dir / "metrics_history.json").write_text(json.dumps(log_history, indent=2) + "\n", encoding="utf-8")

    meta = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_name": run_name,
        "model": args.model,
        "smoke_test": args.smoke_test,
        "train_pairs": len(raw_train),
        "eval_pairs": len(raw_eval),
        "hyperparams": {
            "beta": args.beta,
            "loss_type": args.loss_type,
            "lr": args.lr,
            "epochs": args.epochs,
            "sft_warmup_epochs": args.sft_warmup_epochs,
            "sft_lr": args.sft_lr,
            "r": args.r,
            "lora_alpha": lora_alpha,
            "lora_dropout": args.lora_dropout,
            "target_modules": target_modules,
            "enable_thinking": args.enable_thinking,
            "effective_batch_size": args.batch_size * args.grad_accum,
            "max_length": args.max_length,
            "attn_impl": attn_impl,
        },
        "adapter_base": str(out_dir / "sft_base") if args.sft_warmup_epochs > 0 else args.model,
        "eval_epoch0": eval_on_start_metrics,
        "train_metrics": train_result.metrics,
        "eval_metrics": eval_metrics,
        "eval_trajectory": [row for row in log_history if "eval_loss" in row],
    }
    (out_dir / "run_config.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[Train] Saved adapter + run_config.json -> {out_dir}", flush=True)
    print(json.dumps({"train": train_result.metrics, "eval": eval_metrics}, indent=2), flush=True)

    if args.merge_output is not None:
        merge_lora_adapter(out_dir, args.merge_output, base_model=None)  # read from run_config (adapter_base)

    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Steps 5-6: TRL BF16 LoRA DPOTrainer with sweeps for beta, lr, r, and optional SFT warm-start."
    )
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_CKPT_DIR)
    parser.add_argument("--run-name", type=str, default=None)

    # Core DPO / LoRA sweep knobs
    parser.add_argument("--beta", type=float, default=0.1, help="DPO KL penalty beta (try 0.05, 0.1, 0.25)")
    parser.add_argument("--loss-type", type=str, default="sigmoid", choices=("sigmoid", "ipo", "kto_pair", "apo_zero"))
    parser.add_argument("--lr", type=float, default=1e-5, help="Learning rate (try 5e-6, 1e-5, 2e-5)")
    parser.add_argument("--r", type=int, default=32, help="LoRA rank (try 16 or 32)")
    parser.add_argument("--alpha", type=int, default=None, help="LoRA alpha (default: 2 * r)")
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument(
        "--target-modules",
        type=str,
        default="all-linear",
        choices=("all-linear", "attn-mlp"),
        help="LoRA target modules: 'all-linear' includes Qwen3.5 Gated DeltaNet + attention + MLP; 'attn-mlp' skips GDN layers",
    )
    parser.add_argument(
        "--enable-thinking",
        action="store_true",
        help="Enable Qwen3/3.5 <think> template mode during training (default: False for direct prose)",
    )
    parser.add_argument("--epochs", type=float, default=1.0, help="DPO epochs (1.0 recommended to avoid overfit)")
    parser.add_argument("--sft-warmup-epochs", type=float, default=0.0, help="Optional SFT warm-start epochs (e.g. 0.5)")
    parser.add_argument("--sft-lr", type=float, default=5e-5)

    # Batch / memory / sequence config (tuned for RTX PRO 6000 96GB BF16)
    parser.add_argument("--batch-size", type=int, default=2, help="Per-device micro-batch size")
    parser.add_argument("--grad-accum", type=int, default=8, help="Gradient accumulation steps (effective batch = bs * ga)")
    parser.add_argument("--max-length", type=int, default=1536)
    parser.add_argument("--max-prompt-length", type=int, default=512)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--attn-impl", type=str, default="auto", choices=("auto", "flash_attention_2", "sdpa", "eager"))
    parser.add_argument("--report-to", type=str, default="none", help="Logging backend (none, wandb, tensorboard)")
    parser.add_argument("--seed", type=int, default=42)

    # Smoke test & limits
    parser.add_argument("--smoke-test", action="store_true", help="Fast 100-pair sanity check before committing a full run")
    parser.add_argument("--limit-train", type=int, default=None)
    parser.add_argument("--limit-eval", type=int, default=None)

    # Merge utility
    parser.add_argument("--merge-adapter", type=Path, default=None, help="Standalone mode: merge an existing adapter dir and exit")
    parser.add_argument("--merge-output", type=Path, default=None, help="Output directory for merged BF16 weights")
    args = parser.parse_args()

    if args.merge_adapter is not None:
        if args.merge_output is None:
            args.merge_output = args.merge_adapter.parent / f"{args.merge_adapter.name}_merged"
        merge_lora_adapter(args.merge_adapter, args.merge_output, base_model=None if args.model == DEFAULT_MODEL else args.model)
        return

    run_training(args)


if __name__ == "__main__":
    main()
