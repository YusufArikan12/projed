# Local Map-Reduce Summarization: Technical Report

**Student:** [Name]  
**Date:** [Date]  
**Source:** H. G. Wells, *The Time Machine*, Project Gutenberg eBook 35, plain-text edition.  
**Repository / Drive link:** [Add after publishing]

## Method

The Python program uses the local Ollama model `qwen2.5:3b-instruct-q4_K_M` (Q4_K_M, 3B parameters). Its published maximum context is 32,768 tokens; I set Ollama `num_ctx` to 2,048. Generation uses temperature 0.0, seed 42, 220 output tokens per map call, and up to 700 output tokens for Reduce and the baseline. Installed Ollama client version: 0.40.12. The tokenizer is `Qwen/Qwen2.5-3B-Instruct`.

The complete source contains **42,947 tokens** by the matching Qwen tokenizer, so it exceeds the selected context. The chunker packs paragraph units up to the chosen token budget and uses sentence boundaries for paragraphs that are too large. Chunk overlap is zero. The Map prompt asks for faithful, concise notes; Reduce merges those notes while retaining claims and qualifications. The baseline summarizes only the first context-budgeted portion of the original source.

## Evaluation

Reference summary: the current scores use the starter synopsis in `data/reference_summary.txt`. It was drafted with AI assistance and is not yet a compliant human-written reference. Before submission, write a human reference in your own words and run `py score_results.py`; this recalculates the metrics from the saved generated summaries without repeating inference. ROUGE F-measure is computed with `rouge-score` for ROUGE-1, ROUGE-2, and ROUGE-L.

| System | Chunk size | Chunks | ROUGE-1 | ROUGE-2 | ROUGE-L | Time |
|---|---:|---:|---:|---:|---:|---:|
| Map-Reduce | 700 | 62 | 0.2565 | 0.0485 | 0.1413 | 292.86 s |
| Map-Reduce | 1,000 | 44 | 0.2345 | 0.0484 | 0.1414 | 229.92 s |
| Truncated beginning | — | — | 0.3104 | 0.0541 | 0.1731 | 5.03 s |

These are provisional measured scores against the starter reference; recalculate them after replacing it with a human-written reference. Model output can vary slightly across hardware despite the fixed seed and temperature. The 700-token run made 9 Reduce calls; the 1,000-token run also made 9.

## Discussion

The beginning/middle/end audit found: **Beginning:** the final summaries mention the Time Traveller's fourth-dimension theory. **Middle:** they mention the Eloi and Morlocks. **End:** they omit the final vision of a dying Earth and the Time Traveller's later disappearance. This is a direct content check, not a formal Lost-in-the-Middle benchmark. Processing sections independently gives each section a position near the start of its own prompt, which can reduce position bias. Map compression and repeated Reduce stages can still omit details.

The truncated baseline scored higher than both Map-Reduce settings on all three ROUGE measures. This surprised me because the baseline sees only the beginning. A short reference and repeated terms such as “Time Traveller” and “time” can reward lexical overlap even when a summary does not cover the whole book. Map-Reduce added details from later chapters that the reference did not include, and its 9 Reduce calls compressed information repeatedly. The 700-token chunks took 292.86 seconds and scored slightly higher on ROUGE-1 than 1,000-token chunks (0.2565 vs. 0.2345). ROUGE-2 and ROUGE-L were nearly tied. Larger chunks used fewer Map calls and finished 62.94 seconds faster. These scores do not verify factuality.

## Reproducibility and limitations

All model calls are sent to local Ollama. Configuration: `config.json`. The model, quantization, tokenizer, context size, temperature, seed, and output limits are recorded there. The current reference is AI-assisted, so its scores are provisional until replaced by a human-written reference. ROUGE should be interpreted alongside the source-position fact check. Local runtime depends on available memory and whether Ollama can use CPU/GPU acceleration.

