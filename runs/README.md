# Training runs

Each file holds one training run: what it tested, its settings, and what we observed. Base model: Qwen/Qwen3.5-4B
with LoRA. Raw artifacts live in `colab_runs/` (gitignored).

| # | Run | Tested | Result |
|---|---|---|---|
| 001 | [DPO beta 0.1, 1 ep](001_dpo_beta0.1.md) | DPO with human text as chosen vs Qwen's answers | Slop 4.61 → 3.39; the pairs were too easy (reward accuracy 1.0 in about 7 steps) |
| 002 | [DPO beta 0.25, 0.3 ep](002_dpo_beta0.25_short.md) | Stronger anchor, shorter run | No gain over base |
| 003 | [SFT 5e-5 → DPO](003_sft_warmup_then_dpo.md) | SFT warm-start before DPO | Broke the model (repetition loops) |
| 004 | [SFT probe lr 1e-5](004_sft_probe_lr1e-5.md) | Voice SFT on content-carrying prompts | Voice much closer, but about 33% loops with default sampling |
| 005 | [SFT probe lr 2e-5 + decoding](005_sft_probe_lr2e-5.md) | Higher lr; are the loops a decoding problem? | 2e-5 ≥ 1e-5; Qwen-recommended sampling fixes the loops |
| 006 | [Final SFT lr 2e-5, 2 ep](006_sft_final_lr2e-5_e2.md) | Full 858-row balanced set | Voice 0.65 → 0.205, slop 5.45 → 0.85, coverage held |
