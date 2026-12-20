# Local long-document summarization

This individual project compares a local Ollama Map-Reduce summary with a truncated-beginning baseline and evaluates both with ROUGE-1, ROUGE-2, and ROUGE-L.

## Reproducible experiment

- Ollama model: `qwen2.5:3b-instruct-q4_K_M` (Q4_K_M, 3B), model maximum context: 32,768 tokens.
- `num_ctx`: 2,048; temperature: 0.0; seed: 42; overlap: 0 tokens.
- Chunk sizes: 700 and 1,000 Qwen tokens. Map output limit: 220 tokens; Reduce/baseline: 700 tokens.
- Tokenizer: `Qwen/Qwen2.5-3B-Instruct`, which matches the model family.
- Ollama client/server version used for this setup: 0.40.12. Confirm the actual installed version with `ollama --version` before recording; revise `config.json` if it differs.

The LLM calls go only to `http://localhost:11434`; no cloud inference API is used. The tokenizer download is only tokenizer metadata from Hugging Face, not an inference service. If the course interprets “cloud APIs forbidden” as forbidding even tokenizer downloads, download/cache the tokenizer before the demo or provide the tokenizer files locally.

## Setup (PowerShell)

1. Install Ollama from its official site and confirm it can start locally.
2. In this project folder run:

   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   py -m pip install -r requirements.txt
   ollama pull qwen2.5:3b-instruct-q4_K_M
   py fetch_source.py
   ollama --version
   ```

3. Read `data/source.txt` and rewrite `data/reference_summary.txt` in your own words before using it. The included text is a starter draft, not a substitute for your own human-written evaluation reference. For the live excerpt, inspect its first 2,400 tokenizer tokens and write a separate human reference in `data/live_reference_summary.txt`.
4. Run the full experiment:

   ```powershell
   py pipeline.py
   ```

   Full-document generation can take several minutes or longer on CPU. Complete these whole-source runs before recording.
5. For the continuous live demo on one fixed excerpt with at least three chunks per setting, generate and read the exact first 2,400 Qwen tokens, then write a human summary of that exact excerpt to `data/live_reference_summary.txt`:

   ```powershell
   py prepare_live_excerpt.py
   notepad data\live_excerpt.txt
   notepad data\live_reference_summary.txt
   py pipeline.py --limit-source-tokens 2400 --reference data/live_reference_summary.txt --chunks 600 800 --output outputs/live
   ```

   The excerpt should yield four 600-token chunks and three 800-token chunks. Verify the actual counts shown by the program. This excerpt run is for the video demonstration; official report scores must come from the full-source runs.
7. For the required line-removal demonstration, run `py pipeline.py --chunk-ablation --limit-source-tokens 2400 --chunks 600`. It compares the normal chunker with a version that skips the completed-chunk save, prints the lost token count, and does not call Ollama.
8. Outputs, exact token count, prompt-usage counts, summaries, run times and ROUGE scores are saved to `outputs/results.json` or the selected `--output` folder. Copy measured values into `technical_report.md` and the bracketed cues in `video_script.md` only after a successful run.
9. If you revise the human reference after generating summaries, run `py score_results.py` to recalculate the full-document ROUGE scores without repeating model inference.

## Video live-test plan

For a genuinely live, uncut demonstration, start the excerpt command on screen and let both settings finish. It prints the first three Map outputs and final summaries. Keep the official full-source results separate for the report. Do not claim a metric or output until it appears in the selected results JSON.

## Important interpretation

ROUGE is lexical overlap against one reference, not a complete factuality or quality measure. The English source is used to avoid Turkish tokenization and stemming complications. Record whether key facts from the opening, middle, and ending appear in the generated summary by manually checking `outputs/results.json` against the source. ROUGE output may be low even when a paraphrase is factually sound.

## Files

- `pipeline.py`: chunking, local Map-Reduce calls, truncated baseline, and ROUGE.
- `score_results.py`: recomputes ROUGE if the human reference is edited later.
- `config.json`: all model and generation settings.
- `fetch_source.py`: retrieves the Gutenberg source for a repeatable demonstration.
- `prepare_live_excerpt.py`: writes the exact excerpt to review before authoring its reference.
- `technical_report.md`: four-page report draft (fill in actual run results).
- `video_script.md`: English spoken script and Turkish section explanations.
- `defense_questions.md`: all defense questions with feasibility notes and suggested answers.

