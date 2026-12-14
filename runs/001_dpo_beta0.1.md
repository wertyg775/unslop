# 001: DPO, beta 0.1, 1 epoch

**Tested:** Does DPO with human text as chosen and Qwen's own answers as rejected reduce slop?

**Settings:**
- Qwen3.5-4B + LoRA r 32 (alpha 64, all linear layers)
- DPO sigmoid loss, beta 0.1, lr 1e-5, 1 epoch, effective batch 16
- 1,807 pairs (old reverse-generated prompts, unbalanced sources)
- Eval: 80 prompts, temperature 0.7

**Observed:**
- Slop fell 4.61 → 3.39 per 1k words, and wrap-up endings fell 44% → 34%. Distinct-2 0.957 → 0.934. Sanity unchanged at 75%.
- Strong slop rose (0.24 → 0.31) and em-dashes rose (1.78 → 2.48).
- Reward accuracy hit 1.0 within about 7 steps, and eval loss was flat after about 45% of the epoch. The pairs were too easy to tell apart.
- The model mostly pushed rejected answers down rather than pulling human text up.

**Artifacts:** `colab_runs/checkpoints/qwen35_4b_b010_lr1e5/`, `colab_runs/eval_all/summary_table.md`
