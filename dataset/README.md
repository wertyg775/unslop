# Anti-Slop Human Prose Dataset

Generated: `2026-12-12T17:06:02.060622+00:00`

## Summary
- **Total articles:** 763
- **Total chunks:** 2068 (**train:** 1800 / **eval:** 268)
- **Total words:** 1,023,386 (~1,361,103 tokens)
- **Avg chunk length:** 494.9 words
- **Category split:** {'engineering': 1318, 'essays': 750}

## Indexing & Labels
- `doc_id`: `<source_id>_<4-digit-index>` (e.g. `danluu_0012`)
- `chunk_id`: `<doc_id>_c<2-digit-chunk>` (e.g. `danluu_0012_c03`)
- `category`: `engineering` or `essays`
- `split`: `train` or `eval` (assigned at whole-article granularity — zero leakage)

## Files
- `index.json` — full manifest, per-source pass/fail funnel, and balance stats
- `articles.jsonl` — article-level index
- `chunks.jsonl` — all cleaned prose chunks with metadata & quality scores
- `train.jsonl` / `eval.jsonl` — leak-free splits
- `by_source/<source_id>.jsonl` — chunks grouped per blog

## Per-Source Breakdown

| Source | Author | Category | Status | Articles | Final Chunks | Train / Eval | Words |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| `lethain` | Will Larson | engineering | ok | 94 | 172 | 156 / 16 | 81,770 |
| `danluu` | Dan Luu | engineering | ok | 40 | 250 | 217 / 33 | 127,020 |
| `antirez` | Salvatore Sanfilippo | engineering | ok | 91 | 235 | 214 / 21 | 112,882 |
| `mitchellh` | Mitchell Hashimoto | engineering | ok | 46 | 120 | 101 / 19 | 61,341 |
| `jvns` | Julia Evans | engineering | ok | 133 | 250 | 214 / 36 | 123,677 |
| `filippo` | Filippo Valsorda | engineering | ok | 99 | 203 | 176 / 27 | 102,189 |
| `poteto_blog` | Lauren Tan | engineering | ok | 22 | 48 | 41 / 7 | 23,121 |
| `poteto_x` | Lauren Tan | engineering | ok | 18 | 40 | 38 / 2 | 17,947 |
| `rachel` | Rachel by the Bay | engineering | unreachable: ConnectionError | 0 | 0 | 0 / 0 | 0 |
| `paulgraham` | Paul Graham | essays | ok | 65 | 250 | 221 / 29 | 126,395 |
| `dynomight` | Dynomight | essays | ok | 80 | 250 | 216 / 34 | 126,733 |
| `kalzumeus` | Patrick McKenzie | essays | ok | 58 | 140 | 110 / 30 | 64,997 |
| `bitsaboutmoney` | Patrick McKenzie | essays | ok | 17 | 110 | 96 / 14 | 55,314 |
