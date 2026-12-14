# 006: Final voice SFT, lr 2e-5, 2 epochs (858 rows)

**Tested:** The full, source-balanced dataset with the settings chosen from 004 and 005.

**Settings:**
- Qwen3.5-4B + LoRA r 32 (alpha 64), completion-only loss
- lr 2e-5, 2 epochs (108 steps), effective batch 16, cosine, warmup 5%
- 858 rows from prompts_v2, 78 per source group
- Checkpoint and eval every 0.25 epoch
- Eval sampling: temperature 0.7, top_p 0.8, top_k 20, presence_penalty 1.5

**Observed:**
- Eval loss fell 1.959 → 1.906 and was flat after about 1.5 epochs, with no overfitting.
- Final adapter against base:
  - voice distance: 0.65 → 0.205 held-out (human 0.08), 0.72 → 0.32 unseen
  - slop per 1k words: 5.45 → 0.85
  - wrap-up endings: 17% → 4%
  - coverage: 0.65 → 0.70 (same as human)
  - made-up specifics per 1k words: 6.05 → 2.59 (same as human)
  - sanity: 75% → 87.5%
- Loops were flagged on 3.6% of outputs (5 of 138). Read by hand, 1 is a real loop and 4 are false positives.
- Checkpoints after epoch 1 differ by no more than sampling noise: the @108 and final checkpoints have the same weights yet score differently.
- Weaknesses: outputs run at about 62% of the requested length, and sentences are shorter and less varied than the authors' sentences.

**Artifacts:** `colab_runs/sft/final/` (adapter at `checkpoints/voice_lr2e-5_e2/final/`; full write-up in `REPORT.md`)
