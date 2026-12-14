# 002: DPO, beta 0.25, 0.3 epoch

**Tested:** Since 001 stopped improving early, does a stronger KL anchor (higher beta) with a shorter run keep the gains with less drift?

**Settings:** Same as 001, except beta 0.25 and 0.3 epoch (about 34 steps).

**Observed:**
- No improvement: slop 4.75 per 1k (base 4.61), wrap-up 35%, distinct-2 0.947, sanity 75%.
- The short, strongly anchored run barely moved the model. Pushing harder (001) is what helped.

**Artifacts:** `colab_runs/checkpoints/qwen35_4b_b025_e03/`
