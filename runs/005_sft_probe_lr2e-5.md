# 005: SFT probe, lr 2e-5, 3 epochs (621 rows), plus decoding test

**Tested:** (a) Does a higher lr help? (b) Is the looping in 004 caused by decoding?

**Settings:**
- Same as 004, except lr 2e-5
- Decoding test, re-scoring the @60, @80 and final checkpoints of 004 and 005:
  - Qwen-recommended sampling: top_p 0.8, top_k 20, presence_penalty 1.5
  - repetition_penalty 1.1
  - presence 1.0
  - presence 0.5 + repetition 1.05

**Observed:**
- Eval loss 1.983 → 1.905, flat after about epoch 2. It matched or beat 1e-5 on every metric (voice 0.23, wrap-up 1–4%, coverage 0.66–0.69).
- With default sampling it still looped about 30–40%, so the looping does not depend on lr.
- **Qwen-recommended sampling fixed it:** loops fell to 1–6% (mostly detector false positives) and distinct-2 recovered to about 0.92. Best: @80, with voice 0.204 held-out and 0.364 unseen.
- repetition_penalty 1.1 also cut loops but dropped coverage to 0.58. Presence 1.0 let loops return (12–15%).
- Outputs come out at about 60–65% of the requested length whatever the penalty.
- The adapter and curve file were lost when Colab reclaimed the VM; the numbers above come from logs.

**Artifacts:** `colab_runs/sft/probe/decode/` (decoding experiment outputs)
