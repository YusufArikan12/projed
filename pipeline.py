"""Reproducible local Ollama Map-Reduce summarization experiment."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import requests
from rouge_score import rouge_scorer
import truststore
from transformers import AutoTokenizer

truststore.inject_into_ssl()

ROOT = Path(__file__).resolve().parent


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def make_chunks(text: str, tokenizer, max_tokens: int, overlap_tokens: int = 0,
                drop_completed_chunks: bool = False) -> list[str]:
    """Pack whole paragraphs; split only an oversized paragraph at sentence boundaries."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    pieces: list[str] = []
    for paragraph in paragraphs:
        if len(tokenizer.encode(paragraph, add_special_tokens=False)) <= max_tokens:
            pieces.append(paragraph)
            continue
        sentences = re.split(r"(?<=[.!?])\s+", paragraph)
        current = ""
        for sentence in sentences:
            proposed = f"{current} {sentence}".strip()
            if current and len(tokenizer.encode(proposed, add_special_tokens=False)) > max_tokens:
                pieces.append(current)
                current = sentence
            else:
                current = proposed
            if len(tokenizer.encode(current, add_special_tokens=False)) > max_tokens:
                ids = tokenizer.encode(current, add_special_tokens=False)
                pieces.extend(tokenizer.decode(ids[i:i + max_tokens]) for i in range(0, len(ids), max_tokens))
                current = ""
        if current:
            pieces.append(current)

    chunks: list[str] = []
    carry = ""
    for piece in pieces:
        candidate = f"{carry}\n\n{piece}".strip() if carry else piece
        if carry and len(tokenizer.encode(candidate, add_special_tokens=False)) > max_tokens:
            if not drop_completed_chunks:  # Removing this save loses the completed carry text.
                chunks.append(carry if carry else piece)
            if overlap_tokens:
                previous_ids = tokenizer.encode(chunks[-1], add_special_tokens=False)
                carry = tokenizer.decode(previous_ids[-overlap_tokens:]) if previous_ids else ""
                candidate = f"{carry}\n\n{piece}".strip()
            else:
                carry = ""
            if len(tokenizer.encode(candidate, add_special_tokens=False)) > max_tokens:
                carry = piece
            else:
                carry = candidate
        else:
            carry = candidate
    if carry:
        chunks.append(carry)
    oversized = [len(tokenizer.encode(chunk, add_special_tokens=False)) for chunk in chunks
                 if len(tokenizer.encode(chunk, add_special_tokens=False)) > max_tokens]
    if oversized:
        raise ValueError(f"Chunker produced a chunk above the {max_tokens}-token limit: {oversized[0]} tokens")
    return chunks


def ollama_generate(cfg: dict, prompt: str, max_tokens: int) -> tuple[str, dict]:
    payload = {
        "model": cfg["model"],
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": cfg["temperature"],
            "seed": cfg["seed"],
            "num_ctx": cfg["num_ctx"],
            "num_predict": max_tokens,
        },
    }
    response = requests.post(f"{cfg['ollama_url']}/api/generate", json=payload, timeout=900)
    if response.status_code == 404:
        raise RuntimeError(
            f"Ollama returned HTTP 404 for model '{cfg['model']}'. "
            f"Check `ollama list` and `ollama show {cfg['model']}`. Server response: {response.text}"
        )
    response.raise_for_status()
    data = response.json()
    return data["response"].strip(), data


def map_reduce(cfg: dict, tokenizer, text: str, chunk_tokens: int) -> dict:
    chunks = make_chunks(text, tokenizer, chunk_tokens, cfg["overlap_tokens"])
    map_outputs, timings = [], []
    for i, chunk in enumerate(chunks, 1):
        prompt = ("Summarize this source passage faithfully in concise English. Preserve names, "
                  "dates, claims, evidence, and uncertainty. Do not add facts.\n\nPASSAGE:\n" + chunk)
        start = time.perf_counter()
        out, usage = ollama_generate(cfg, prompt, cfg["map_max_tokens"])
        timings.append(time.perf_counter() - start)
        map_outputs.append({"chunk": i, "text": out, "prompt_eval_count": usage.get("prompt_eval_count"),
                            "eval_count": usage.get("eval_count")})
        chunk_token_count = len(tokenizer.encode(chunk, add_special_tokens=False))
        print(f"Map {i}/{len(chunks)} complete ({chunk_token_count} tokens, {len(chunk)} characters)")
        print(f"--- MAP OUTPUT {i} ---\n{out}\n")
    # Reduce in levels when all map notes cannot fit in one context window.
    reduce_calls = []
    current = [x["text"] for x in map_outputs]
    final_input_budget = cfg["num_ctx"] - cfg["reduce_max_tokens"] - 140

    def pack_notes(notes: list[str], budget: int) -> list[list[str]]:
        groups: list[list[str]] = []
        group: list[str] = []
        for note in notes:
            proposed = group + [note]
            prompt_tokens = len(tokenizer.encode("Combine notes faithfully.\n\n" + "\n\n".join(proposed), add_special_tokens=False))
            if group and prompt_tokens > budget:
                groups.append(group)
                group = [note]
            else:
                group = proposed
        if group:
            groups.append(group)
        return groups

    while len(tokenizer.encode("\n\n".join(current), add_special_tokens=False)) > final_input_budget:
        groups = pack_notes(current, cfg["num_ctx"] - 320 - 140)
        if len(groups) >= len(current):
            raise ValueError("Reduce notes cannot be compressed to fit num_ctx; lower map output tokens or raise num_ctx.")
        compressed = []
        for group in groups:
            reduce_prompt = ("Combine these notes faithfully. Remove repetition, preserve important facts and "
                             "qualifications, and add no facts.\n\nNOTES:\n" + "\n\n".join(group))
            out, usage = ollama_generate(cfg, reduce_prompt, 320)
            compressed.append(out)
            reduce_calls.append(usage)
        current = compressed
    reduce_prompt = ("Combine the notes into one coherent, accurate master summary. Remove repetition, "
                     "retain facts from all parts, keep the source's qualifications, and add no outside facts.\n\n"
                     "MAP NOTES:\n" + "\n\n".join(current))
    final, reduce_usage = ollama_generate(cfg, reduce_prompt, cfg["reduce_max_tokens"])
    reduce_calls.append(reduce_usage)
    return {"chunk_size": chunk_tokens, "chunks": len(chunks), "map_outputs": map_outputs,
            "summary": final, "map_seconds": round(sum(timings), 2),
            "reduce_seconds": round(sum(x.get("total_duration", 0) for x in reduce_calls) / 1e9, 2),
            "reduce_calls": len(reduce_calls),
            "reduce_prompt_eval_counts": [x.get("prompt_eval_count") for x in reduce_calls]}


def truncated_baseline(cfg: dict, tokenizer, text: str) -> dict:
    # Match the same available context budget: truncate the document after num_ctx tokens,
    # reserving 300 tokens for the prompt and requested answer.
    budget = max(64, cfg["num_ctx"] - cfg["baseline_max_tokens"] - 120)
    first = tokenizer.decode(tokenizer.encode(text, add_special_tokens=False)[:budget])
    prompt = "Summarize the following beginning of a long document faithfully.\n\n" + first
    start = time.perf_counter()
    summary, usage = ollama_generate(cfg, prompt, cfg["baseline_max_tokens"])
    return {"summary": summary, "input_tokens": len(tokenizer.encode(first, add_special_tokens=False)),
            "seconds": round(time.perf_counter() - start, 2),
            "prompt_eval_count": usage.get("prompt_eval_count")}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument("--chunks", type=int, nargs="*", help="Override chunk sizes, e.g. --chunks 500 800")
    parser.add_argument("--reference", type=Path, help="Use a reference for a selected excerpt/demo")
    parser.add_argument("--limit-source-tokens", type=int,
                        help="Run on the first N tokens; use a human-written reference for that exact excerpt")
    parser.add_argument("--chunk-ablation", action="store_true",
                        help="Demonstrate the effect of omitting the completed-chunk save line")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()
    cfg = load_json(args.config)
    source = ROOT / cfg["source_path"]
    reference = args.reference or (ROOT / cfg["reference_path"])
    if not source.exists() or (not reference.exists() and not args.chunk_ablation):
        print("Add a long plain-text source at data/source.txt and your human reference at "
              "data/reference_summary.txt. See README.md.", file=sys.stderr)
        return 2
    text = source.read_text(encoding="utf-8")
    print("Loading matching Qwen tokenizer (first run may download tokenizer files)...")
    tokenizer = AutoTokenizer.from_pretrained(cfg["tokenizer"])
    full_tokens = len(tokenizer.encode(text, add_special_tokens=False))
    if args.limit_source_tokens:
        text = tokenizer.decode(tokenizer.encode(text, add_special_tokens=False)[:args.limit_source_tokens])
    sizes = args.chunks or cfg["chunk_sizes"]
    if args.chunk_ablation:
        print("Chunking check; no Ollama call is made.")
        for size in sizes:
            intact = make_chunks(text, tokenizer, size, cfg["overlap_tokens"])
            broken = make_chunks(text, tokenizer, size, cfg["overlap_tokens"], drop_completed_chunks=True)
            intact_tokens = sum(len(tokenizer.encode(part, add_special_tokens=False)) for part in intact)
            broken_tokens = sum(len(tokenizer.encode(part, add_special_tokens=False)) for part in broken)
            print(f"Chunk limit {size}: correct={len(intact)} chunks/{intact_tokens} tokens; "
                  f"save-line removed={len(broken)} chunks/{broken_tokens} tokens")
        print("First correct chunk:\n" + (intact[0][:600] if intact else "<none>"))
        print("First ablated chunk:\n" + (broken[0][:600] if broken else "<none>"))
        return 0
    ref = reference.read_text(encoding="utf-8").strip()
    print(f"Model: {cfg['model']} | Ollama: {cfg['ollama_version']} | num_ctx: {cfg['num_ctx']} / "
          f"model max: {cfg['model_max_context']}")
    print(f"Full source token count: {full_tokens} | evaluated excerpt tokens: "
          f"{len(tokenizer.encode(text, add_special_tokens=False))} | characters: {len(text)}")
    results = {"settings": cfg, "source_tokens": full_tokens,
               "reference_path": str(reference),
               "reference_sha256": hashlib.sha256(ref.encode("utf-8")).hexdigest(),
               "runs": []}
    for size in sizes:
        print(f"\n=== Map-Reduce with chunk size {size} ===")
        run = map_reduce(cfg, tokenizer, text, size)
        scores = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=False).score(ref, run["summary"])
        run["rouge"] = {key: round(value.fmeasure, 4) for key, value in scores.items()}
        print("\nFINAL SUMMARY\n" + run["summary"])
        print("ROUGE:", run["rouge"])
        results["runs"].append(run)
    print("\n=== Truncated beginning baseline ===")
    baseline = truncated_baseline(cfg, tokenizer, text)
    scores = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=False).score(ref, baseline["summary"])
    baseline["rouge"] = {key: round(value.fmeasure, 4) for key, value in scores.items()}
    results["baseline"] = baseline
    print("BASELINE SUMMARY\n" + baseline["summary"])
    print("BASELINE ROUGE:", baseline["rouge"])
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved complete outputs to {args.output / 'results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

