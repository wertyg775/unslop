"""Voice SFT: BF16 LoRA on (content-carrying prompt -> human chunk), loss on the completion only.

  uv run train-sft --run-name voice_lr1e5 --lr 1e-5 --epochs 3
  uv run train-sft --smoke-test

Training curve: eval loss on held-out prompts_v2/eval.jsonl at step 0 and every --eval-every epochs, with an adapter
checkpoint saved at the same points (checkpoint-<step>/), so `eval-sft` can add generation metrics per checkpoint.
Outputs in checkpoints/<run>/: final/ adapter, metrics_history.json (raw log), curve.csv, loss_curve.png, run_config.json.
"""

from __future__ import annotations

import argparse
import csv
import inspect
import json
import math
import random
from datetime import datetime, timezone
from pathlib import Path

from sft.helpers import CKPT_DIR, DEFAULT_MODEL, PROMPTS_DIR, format_prompt, load_pairs, resolve_lora_targets


def build_examples(rows: list[dict], tokenizer, max_length: int) -> tuple[list[dict], int]:
    eos_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if eos_id is None or eos_id == tokenizer.unk_token_id:
        eos_id = tokenizer.eos_token_id
    out, dropped = [], 0
    for r in rows:
        prefix = tokenizer(format_prompt(tokenizer, r["prompt"]), add_special_tokens=False)["input_ids"]
        comp = tokenizer(r["chosen"].strip(), add_special_tokens=False)["input_ids"] + [eos_id]
        if len(prefix) + len(comp) > max_length:
            dropped += 1  # never truncate: a cut-off completion without EOS teaches the model not to stop
            continue
        out.append({"input_ids": prefix + comp, "labels": [-100] * len(prefix) + comp})
    return out, dropped


class Collator:
    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, batch: list[dict]) -> dict:
        import torch

        n = max(len(b["input_ids"]) for b in batch)
        ids = [b["input_ids"] + [self.pad_id] * (n - len(b["input_ids"])) for b in batch]
        labels = [b["labels"] + [-100] * (n - len(b["labels"])) for b in batch]
        mask = [[1] * len(b["input_ids"]) + [0] * (n - len(b["input_ids"])) for b in batch]
        return {"input_ids": torch.tensor(ids), "labels": torch.tensor(labels), "attention_mask": torch.tensor(mask)}


def stratified_subset(rows: list[dict], limit: int | None, seed: int) -> list[dict]:
    if not limit or len(rows) <= limit:
        return rows
    rng = random.Random(seed)
    by_src: dict[str, list[dict]] = {}
    for r in rows:
        by_src.setdefault(r["source_id"], []).append(r)
    for v in by_src.values():
        rng.shuffle(v)
    out: list[dict] = []
    while len(out) < limit:
        for k in sorted(by_src):
            if by_src[k] and len(out) < limit:
                out.append(by_src[k].pop())
    return out


def _warmup_kwarg(cfg_cls, ratio: float) -> dict:
    params = inspect.signature(cfg_cls.__init__).parameters
    return {"warmup_ratio": ratio} if "warmup_ratio" in params else {"warmup_steps": ratio}


def write_curve(run_dir: Path, history: list[dict]) -> list[dict]:
    rows: dict[int, dict] = {}
    for h in history:
        step = int(h.get("step", 0))
        row = rows.setdefault(step, {"step": step, "epoch": round(float(h.get("epoch", 0.0)), 4)})
        if "loss" in h:
            row["train_loss"] = h["loss"]
        if "eval_loss" in h:
            row["eval_loss"] = h["eval_loss"]
            row["eval_ppl"] = round(math.exp(min(h["eval_loss"], 20)), 3)
        if "learning_rate" in h:
            row["lr"] = h["learning_rate"]
    curve = [rows[k] for k in sorted(rows)]
    with (run_dir / "curve.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["step", "epoch", "train_loss", "eval_loss", "eval_ppl", "lr"])
        w.writeheader()
        for r in curve:
            w.writerow(r)
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        tr = [(r["epoch"], r["train_loss"]) for r in curve if "train_loss" in r]
        ev = [(r["epoch"], r["eval_loss"]) for r in curve if "eval_loss" in r]
        fig, ax = plt.subplots(figsize=(7, 4))
        if tr:
            ax.plot(*zip(*tr), label="train loss", alpha=0.6)
        if ev:
            ax.plot(*zip(*ev), marker="o", label="eval loss (held-out)")
        ax.set_xlabel("epoch")
        ax.set_ylabel("loss (completion tokens)")
        ax.set_title(run_dir.name)
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(run_dir / "loss_curve.png", dpi=120)
        plt.close(fig)
    except Exception as e:  # plotting is a nicety, never fail a run on it
        print(f"[SFT] loss plot skipped: {e}", flush=True)
    return curve


def run(args: argparse.Namespace) -> Path:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

    run_name = args.run_name or ("voice_smoke" if args.smoke_test else f"voice_lr{args.lr:g}_e{args.epochs:g}_r{args.r}")
    run_dir = args.output_root / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_rows = load_pairs(args.train_file)
    eval_rows = stratified_subset(load_pairs(args.eval_file), args.eval_limit, args.seed)
    if args.smoke_test:
        train_rows, eval_rows = train_rows[:64], eval_rows[:16]
    train_ex, drop_tr = build_examples(train_rows, tokenizer, args.max_length)
    eval_ex, drop_ev = build_examples(eval_rows, tokenizer, args.max_length)
    n_comp = sum(sum(l != -100 for l in e["labels"]) for e in train_ex)
    print(f"[SFT] train={len(train_ex)} (dropped {drop_tr} > {args.max_length} tok) | eval={len(eval_ex)} "
          f"(dropped {drop_ev}) | completion tokens/epoch={n_comp}", flush=True)

    # Show exactly what the model is trained on for one example (prefix is masked, completion is learned).
    ex = train_ex[0]
    k = sum(l == -100 for l in ex["labels"])
    print("[SFT] example prefix tail:", repr(tokenizer.decode(ex["input_ids"][max(0, k - 40):k])), flush=True)
    print("[SFT] example completion head:", repr(tokenizer.decode(ex["input_ids"][k:k + 30])), flush=True)
    print("[SFT] example completion tail:", repr(tokenizer.decode(ex["input_ids"][-8:])), flush=True)

    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda",
                                                 attn_implementation="sdpa")
    model.config.use_cache = False
    model.enable_input_require_grads()
    targets = resolve_lora_targets(model)
    lora_alpha = args.alpha or args.r * 2
    model = get_peft_model(model, LoraConfig(r=args.r, lora_alpha=lora_alpha, lora_dropout=args.lora_dropout,
                                             bias="none", task_type="CAUSAL_LM", target_modules=targets))
    model.print_trainable_parameters()

    eff_bs = args.batch_size * args.grad_accum
    steps_per_epoch = math.ceil(len(train_ex) / eff_bs)
    ckpt_every = max(1, round(steps_per_epoch * args.eval_every))
    print(f"[SFT] steps/epoch={steps_per_epoch} | eval+checkpoint every {ckpt_every} steps "
          f"(~{args.eval_every:g} epoch) | total≈{math.ceil(steps_per_epoch * args.epochs)}", flush=True)

    targs = TrainingArguments(
        output_dir=str(run_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        **_warmup_kwarg(TrainingArguments, args.warmup_ratio),
        weight_decay=args.weight_decay,
        max_grad_norm=1.0,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=2,
        eval_strategy="steps",
        eval_steps=ckpt_every,
        save_strategy="no" if args.smoke_test else "steps",
        save_steps=ckpt_every,
        save_only_model=True,
        report_to="none",
        seed=args.seed,
        remove_unused_columns=False,
        dataloader_num_workers=2,
    )
    trainer = Trainer(model=model, args=targs, train_dataset=train_ex, eval_dataset=eval_ex,
                      data_collator=Collator(tokenizer.pad_token_id))

    eval0 = trainer.evaluate()
    print(f"[SFT] step-0 eval: {json.dumps(eval0)}", flush=True)
    trainer.state.log_history.append({**eval0, "step": 0, "epoch": 0.0})
    result = trainer.train()
    final_eval = trainer.evaluate()

    final_dir = run_dir / "final"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))

    history = list(trainer.state.log_history)
    (run_dir / "metrics_history.json").write_text(json.dumps(history, indent=2) + "\n")
    curve = write_curve(run_dir, history)
    cfg = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_name": run_name,
        "model": args.model,
        "adapter_base": args.model,
        "train_file": str(args.train_file),
        "eval_file": str(args.eval_file),
        "train_examples": len(train_ex), "eval_examples": len(eval_ex),
        "dropped_too_long": {"train": drop_tr, "eval": drop_ev},
        "hyperparams": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "lora": {"r": args.r, "alpha": lora_alpha, "dropout": args.lora_dropout, "targets": targets},
        "steps_per_epoch": steps_per_epoch, "checkpoint_every_steps": ckpt_every,
        "eval_step0": eval0, "eval_final": final_eval, "train_metrics": result.metrics,
        "curve": curve,
    }
    (run_dir / "run_config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    print(f"[SFT] done -> {run_dir} | eval loss {eval0['eval_loss']:.4f} -> {final_eval['eval_loss']:.4f}", flush=True)
    return run_dir


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--train-file", type=Path, default=PROMPTS_DIR / "train.jsonl")
    ap.add_argument("--eval-file", type=Path, default=PROMPTS_DIR / "eval.jsonl")
    ap.add_argument("--eval-limit", type=int, default=160, help="Held-out rows for eval loss (stratified by source)")
    ap.add_argument("--output-root", type=Path, default=CKPT_DIR)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--eval-every", type=float, default=0.25, help="Epoch fraction between eval loss + checkpoint")
    ap.add_argument("--r", type=int, default=32)
    ap.add_argument("--alpha", type=int, default=None, help="LoRA alpha (default 2*r)")
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-length", type=int, default=2048)
    ap.add_argument("--warmup-ratio", type=float, default=0.05)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke-test", action="store_true", help="64 train / 16 eval rows, no checkpoints")
    run(ap.parse_args())


if __name__ == "__main__":
    main()
