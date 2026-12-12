"""Steps 5-6: TRL BF16 LoRA DPO training (with optional SFT warm-start and adapter merging).

Usage examples (on the RTX PRO 6000 96GB machine):
  # 1) 2-minute smoke test on 100 pairs
  uv run train-dpo --model meta-llama/Llama-3.1-8B-Instruct --smoke-test

  # 2) Run 1 (baseline recipe: 1 epoch, beta=0.1, lr=1e-5, r=32)
  uv run train-dpo --model meta-llama/Llama-3.1-8B-Instruct --run-name llama8b_b010_lr1e5 --beta 0.1 --lr 1e-5 --r 32

  # 3) Sweep beta=0.05 vs 0.25 or add a 0.5-epoch SFT warm-start
  uv run train-dpo --model meta-llama/Llama-3.1-8B-Instruct --run-name llama8b_b005_lr1e5 --beta 0.05 --lr 1e-5 --r 32
  uv run train-dpo --model meta-llama/Llama-3.1-8B-Instruct --run-name llama8b_sft05_b010 --sft-warmup-epochs 0.5 --beta 0.1

  # 4) Merge winning LoRA adapter into standalone BF16 weights
  uv run train-dpo --merge-adapter checkpoints/llama8b_b010_lr1e5 --merge-output checkpoints/llama8b_deslop_merged
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_DATASET_DIR = Path(__file__).resolve().parents[1] / "dataset"
DEFAULT_CKPT_DIR = Path(__file__).resolve().parents[2] / "checkpoints"
DEFAULT_MODEL = "meta-llama/Llama-3.1-8B-Instruct"

ALL_LINEAR_TARGETS = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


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


def _to_dpo_chat_rows(rows: list[dict]) -> list[dict]:
    """Convert raw pairs to TRL conversational DPO format so the model's exact chat template is used."""
    return [
        {
            "prompt": [{"role": "user", "content": r["prompt"]}],
            "chosen": [{"role": "assistant", "content": r["chosen"]}],
            "rejected": [{"role": "assistant", "content": r["rejected"]}],
        }
        for r in rows
    ]


def _to_sft_chat_rows(rows: list[dict]) -> list[dict]:
    return [
        {
            "messages": [
                {"role": "user", "content": r["prompt"]},
                {"role": "assistant", "content": r["chosen"]},
            ]
        }
        for r in rows
    ]


def merge_lora_adapter(adapter_dir: Path, output_dir: Path, base_model: str | None = None) -> None:
    """Merge a trained LoRA adapter into standalone BF16 weights for vLLM/GGUF serving."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    run_cfg_path = adapter_dir / "run_config.json"
    if base_model is None and run_cfg_path.exists():
        base_model = json.loads(run_cfg_path.read_text(encoding="utf-8")).get("model")
    if base_model is None:
        adapter_cfg = adapter_dir / "adapter_config.json"
        if adapter_cfg.exists():
            base_model = json.loads(adapter_cfg.read_text(encoding="utf-8")).get("base_model_name_or_path")
    if not base_model:
        raise ValueError("Could not infer base model; pass --model explicitly.")

    print(f"[Merge] Loading base={base_model} + adapter={adapter_dir}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(adapter_dir)
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model = PeftModel.from_pretrained(model, str(adapter_dir))
    merged = model.merge_and_unload()

    output_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(output_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(output_dir))
    print(f"[Merge] Saved merged BF16 model -> {output_dir}", flush=True)


def run_training(args: argparse.Namespace) -> Path:
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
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

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        attn_implementation=attn_impl,
        device_map="auto",
    )
    model.config.use_cache = False

    peft_config = LoraConfig(
        r=args.r,
        lora_alpha=lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=ALL_LINEAR_TARGETS,
    )

    # Optional Step-6 comparison: brief SFT warm-start before DPO
    if args.sft_warmup_epochs > 0:
        from peft import get_peft_model
        from trl import SFTConfig, SFTTrainer

        print(f"[Train] Running SFT warm-start for {args.sft_warmup_epochs} epochs...", flush=True)
        sft_ds = Dataset.from_list(_to_sft_chat_rows(raw_train))
        sft_model = get_peft_model(model, peft_config)
        sft_cfg = SFTConfig(
            output_dir=str(out_dir / "sft_warmup"),
            num_train_epochs=args.sft_warmup_epochs,
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            learning_rate=args.sft_lr,
            lr_scheduler_type="cosine",
            warmup_ratio=0.1,
            bf16=True,
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            max_length=args.max_length,
            logging_steps=5 if args.smoke_test else 10,
            save_strategy="no",
            report_to="none",
            seed=args.seed,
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

    train_ds = Dataset.from_list(_to_dpo_chat_rows(raw_train))
    eval_ds = Dataset.from_list(_to_dpo_chat_rows(raw_eval)) if raw_eval else None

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
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        max_grad_norm=1.0,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        max_length=args.max_length,
        max_prompt_length=args.max_prompt_length,
        logging_steps=5 if args.smoke_test else 10,
        eval_strategy="steps" if eval_ds is not None else "no",
        eval_steps=10 if args.smoke_test else 25,
        save_strategy="no" if args.smoke_test else "epoch",
        report_to=args.report_to,
        run_name=run_name,
        seed=args.seed,
        remove_unused_columns=False,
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

    train_result = trainer.train()
    eval_metrics = trainer.evaluate() if eval_ds is not None else {}

    trainer.save_model(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))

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
            "effective_batch_size": args.batch_size * args.grad_accum,
            "max_length": args.max_length,
            "attn_impl": attn_impl,
        },
        "train_metrics": train_result.metrics,
        "eval_metrics": eval_metrics,
    }
    (out_dir / "run_config.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[Train] Saved adapter + run_config.json -> {out_dir}", flush=True)
    print(json.dumps({"train": train_result.metrics, "eval": eval_metrics}, indent=2), flush=True)

    if args.merge_output is not None:
        merge_lora_adapter(out_dir, args.merge_output, base_model=args.model)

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
