# Unslopping LLM writing

Most open source models like the Qwen family suffer from LLM ticks like "Its not X, its Y". I'm sure most people working with agents are able to point out these phrases which signals that we are all tired of this phrasing.

The aim of this project is to finetune these models on text that are more human sounding so that reading the output becomes less of a headache. I will also provide a comparison against other methods like RAG for benchmarking.

## Dataset

I prefer writing from creators like @poteto and @antirez on X or Mitchell Hashimoto, founder of Hashicorp. To not overfit on solely technical blogs, I added general blogs that don't cover SWE topics to make sure the prose generalises across topics. Refer @SOURCES.md for full list.

For each text sample, I annotated fields for labels.

### Length metrics
- word_count: count total words
- char_count: count total characters
- est_tokens: rough token estimation for general model training estimation

### Text quality
- sentence_count: How many sentences in this sample?
- slop_hits: count of slop phrases based on typical LLM tics. Regex patterns in `src/scraper/cleaner.py`
- bullet_ratio: fraction of lines as bullet points
- url_ratio: fraction of tokens containing URL eg. http:// or www.
- lexical_ttr: Type-Token ratio, unique words / total words  