# LoRA finetune on writing style

Most open source models like the Qwen family suffer from LLM ticks like "Its not X, its Y". I'm sure most people working with agents are able to point out these phrases which starts to become irritating at some point. Aim of this project is to finetune these models on text that are more human-expert sounding and flows well in a sentence.

## Dataset

When reading technical blogs, I prefer writing from creators like @poteto and @antirez on X or Mitchell Hashimoto, founder of Hashicorp in which they still manually do write-ups. To not overfit on solely technical blogs, I added general blogs that don't cover SWE topics to make sure the model generalises the prose. Refer @SOURCES.md for full list.

### Annotating data

For each text sample, I annotated fields for labels.

Length metrics:
- word_count: count total words
- char_count: count total characters
- est_tokens: rough token estimation for general model training estimation

Text quality:
- sentence_count: How many sentences in this sample?
- slop_hits: count of slop phrases based on typical LLM tics. Regex pattern in `src/scraper/cleaner.py`