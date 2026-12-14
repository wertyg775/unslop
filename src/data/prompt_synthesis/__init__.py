"""Prompt synthesis for voice SFT: write the user prompt that a human-written chunk answers.

Each chunk from the scraped corpus gets a content-carrying prompt (its claims and specifics, no author
phrasing), so SFT learns (prompt -> human text). An LLM writes the prompts in batches; deterministic
checks reject leaks, first person, missing specifics and copied phrasing, and failures are retried.

  spec      the prompt contract: styles, chunk positions, length caps, thresholds
  checks    per-prompt quality checks (leaks, first person, specifics recall, shared n-grams)
  batches   batch prompt construction for the LLM and pilot-row selection
  audit     summary statistics over a synthesized prompt file (CLI)
  workflow  driver that runs the batches through Antigravity's run_workflow runtime

Output: dataset/prompts_v2/{train,eval}.jsonl. The earlier DPO prompts (dataset/prompts/) come from
dpo/generate_pairs.py.
"""
