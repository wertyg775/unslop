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

## Methodology

So how will we finetune the model? We will posttrain the model via DPO (Direct Preference Optimization). DPO trains the policy model to increase its log probabilities against the chosen answer while reducing it against the rejected answer. We give the model signal on what not to do unlike pure SFT (supervised fine-tuning) where the model solely learns what to generate given a question-answer label.

### DPO 
Diagram below shows how posttraining via DPO works.
```mermaid
flowchart TD
    A["Preference pair<br/>prompt + chosen + rejected"]
 
    A --> P["Policy model π"]
    A --> R["Reference model π_ref<br/>frozen copy"]
 
    P --> C["Compare against the reference<br/>r = β · log( π(answer) / π_ref(answer) )<br/>for each answer"]
    R --> C
 
    C --> RC["r_chosen"]
    C --> RR["r_rejected"]
 
    RC --> L["Loss = −log σ( r_chosen − r_rejected )"]
    RR --> L
 
    L --> U["Backprop updates policy only"]
    U -. next batch .-> P
 
    classDef policy fill:#EEEDFE,stroke:#534AB7,color:#3C3489
    classDef frozen fill:#EFEFEF,stroke:#5E5E5E,color:#444444
    classDef chosen fill:#E1F5EE,stroke:#0F6E56,color:#085041
    classDef rejected fill:#FAECE7,stroke:#993C1D,color:#712B13
 
    class P,U policy
    class R frozen
    class RC chosen
    class RR rejected
```
