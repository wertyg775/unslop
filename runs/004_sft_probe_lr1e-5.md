# 004: SFT probe, lr 1e-5, 3 epochs (621 rows)

**Tested:** The new approach: plain SFT on the authors' blended voice, with content-carrying prompts. How does the curve look, and where does it break? Run on the 621 prompts available while agy was out of quota.

**Settings:**
- Qwen3.5-4B + LoRA r 32, completion-only loss
- lr 1e-5, 3 epochs (117 steps), effective batch 16, cosine, warmup 5%
- 621 rows from prompts_v2 (sources unevenly covered)
- Eval: 154 items (88 held-out, 50 unseen, 16 sanity)

**Observed:**
- Eval loss fell 2.029 → 1.920 and was flat after about epoch 2. It never rose.
- Voice distance (held-out) went 0.68 → 0.25, slop 5.17 → about 1.0, and sanity 75% → 87.5%.
- With default sampling (temperature 0.7, top_p 0.95) 12–43% of outputs looped, at every checkpoint. The training texts are clean, so this points to decoding.

**Artifacts:** `colab_runs/sft/probe/`
