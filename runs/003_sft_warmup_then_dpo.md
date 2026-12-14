# 003: SFT warm-start (lr 5e-5) then DPO

**Tested:** Does a short SFT on human text first make the chosen side reachable, so that DPO then works better?

**Settings:**
- SFT: 0.5 epoch on the chosen texts, lr 5e-5, merged into the base
- Then DPO: beta 0.25, lr 1e-5, 0.3 epoch
- Same 1,807 pairs as 001; the SFT-only model was also evaluated

**Observed:**
- The model broke: 57 of 80 outputs got stuck in repetition loops. Distinct-2 fell to 0.58 (0.55 for SFT alone).
- Slop and wrap-up looked excellent (0.44–1.83 per 1k, 0% wrap-up), but only because looping text contains no slop phrases.
- Plain HF generation showed the same loops, so the damage is real and not a vLLM issue. The cause is the SFT learning rate (5e-5) being too high.
- Separately checked: vLLM applies the full LoRA, including the linear-attention layers, so the eval numbers are trustworthy.

**Artifacts:** `colab_runs/checkpoints/qwen35_4b_sft05_b025_e03/`, `colab_runs/hftest_sft_base.log`, `colab_runs/lora_check/`
