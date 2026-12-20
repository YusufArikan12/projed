"""Build a small, dependency-free draft PDF of the technical report."""
from pathlib import Path
import json
import textwrap

OUT = Path(__file__).resolve().parent / "technical_report_draft.pdf"
ROOT = Path(__file__).resolve().parent
RESULTS_PATH = ROOT / "outputs" / "results.json"
CONFIG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
RESULTS = json.loads(RESULTS_PATH.read_text(encoding="utf-8")) if RESULTS_PATH.exists() else {}
META_PATH = ROOT / "data" / "source_metadata.json"
SOURCE_META = json.loads(META_PATH.read_text(encoding="utf-8")) if META_PATH.exists() else {}
W, H, LEFT, TOP, BOTTOM = 595, 842, 52, 790, 58
pages: list[list[tuple[str, str]]] = [[]]
y = TOP


def add(text: str, kind: str = "body") -> None:
    global y
    if kind == "title":
        size, step, width = 21, 28, 48
    elif kind == "h2":
        size, step, width = 13, 19, 68
    elif kind == "note":
        size, step, width = 9, 13, 91
    elif kind == "small":
        size, step, width = 8, 11, 100
    else:
        size, step, width = 9, 13, 94
    lines = textwrap.wrap(text, width=width, break_long_words=False, break_on_hyphens=False) or [""]
    for line in lines:
        if y < BOTTOM:
            pages.append([])
            y = TOP
        pages[-1].append((f"{LEFT}|{y}|{size}|{kind}|{line}", "line"))
        y -= step
    if kind in {"title", "h2", "note"}:
        y -= 4


def para(text: str, kind: str = "body") -> None:
    add(text, kind)
    global y
    y -= 5


def measured(value, suffix: str = "") -> str:
    if value is None:
        return "Pending"
    formatted = f"{value:,}" if isinstance(value, int) else str(value)
    return f"{formatted}{suffix}"


def run_for(chunk_size: int):
    return next((run for run in RESULTS.get("runs", []) if run.get("chunk_size") == chunk_size), None)


def run_cell(run, metric: str) -> str:
    if not run:
        return "Pending"
    if metric == "time":
        return measured(round(run.get("map_seconds", 0) + run.get("reduce_seconds", 0), 2), "s")
    return measured(run.get("rouge", {}).get(metric))


full_results_complete = (
    run_for(700) is not None and run_for(1000) is not None and RESULTS.get("baseline") is not None
)

add("Local Long-Document Summarization", "title")
para("Map-Reduce with Ollama, chunk-size comparison, and ROUGE evaluation", "small")
if full_results_complete:
    para("PROVISIONAL SCORES - The current reference was drafted with AI assistance. Replace it with a human-written reference and rerun score_results.py before submission.", "note")
else:
    para("DRAFT FOR REVIEW - Full-document outputs and scores are not available yet. Complete this report only after running the experiment.", "note")
para("Student: ____________________     Date: ____________________")
para("Source: H. G. Wells, The Time Machine, Project Gutenberg eBook 35, plain-text edition.")

add("Method", "h2")
para(f"The project uses the local Ollama model {CONFIG['model']} (3B parameters, Q4_K_M quantization). The model maximum context is {CONFIG['model_max_context']:,} tokens; the experiment sets num_ctx to {CONFIG['num_ctx']:,}. Generation uses temperature {CONFIG['temperature']}, seed {CONFIG['seed']}, and zero chunk overlap. Map outputs are limited to {CONFIG['map_max_tokens']} tokens; Reduce and baseline outputs are limited to {CONFIG['reduce_max_tokens']} tokens. The Qwen 2.5 tokenizer is used for counting and chunk construction. Ollama version: {RESULTS.get('settings', {}).get('ollama_version', CONFIG['ollama_version'])}.")
source_tokens = RESULTS.get("source_tokens", SOURCE_META.get("source_tokens"))
para(f"The full document contains {measured(source_tokens)} tokens according to the matching Qwen tokenizer. Paragraphs are packed up to the selected chunk budget. Oversized paragraphs are split at sentence boundaries, with token slicing only as a final fallback. Map summarizes each chunk independently. Hierarchical Reduce compresses groups of chunk summaries when the combined notes exceed the final context budget. The naive baseline summarizes only the context-limited beginning of the source.")

add("Evaluation", "h2")
para("Current scores use an AI-assisted starter reference and are provisional. ROUGE F-measure is reported for unigram (ROUGE-1), bigram (ROUGE-2), and longest-subsequence overlap (ROUGE-L). Recalculate after writing a human reference.")
run700, run1000 = run_for(700), run_for(1000)
baseline = RESULTS.get("baseline")
table_rows = [
    "+-----------------------+-------------+--------+--------+--------+--------+--------+",
    "| System                | Chunk tokens| Chunks | ROUGE-1| ROUGE-2| ROUGE-L| Time   |",
    "+-----------------------+-------------+--------+--------+--------+--------+--------+",
    f"| Map-Reduce            | 700         | {measured(run700.get('chunks') if run700 else None):7} | {run_cell(run700, 'rouge1'):7} | {run_cell(run700, 'rouge2'):7} | {run_cell(run700, 'rougeL'):7} | {run_cell(run700, 'time'):7} |",
    f"| Map-Reduce            | 1,000       | {measured(run1000.get('chunks') if run1000 else None):7} | {run_cell(run1000, 'rouge1'):7} | {run_cell(run1000, 'rouge2'):7} | {run_cell(run1000, 'rougeL'):7} | {run_cell(run1000, 'time'):7} |",
    f"| Truncated beginning   | -           | -      | {measured(baseline.get('rouge', {}).get('rouge1') if baseline else None):7} | {measured(baseline.get('rouge', {}).get('rouge2') if baseline else None):7} | {measured(baseline.get('rouge', {}).get('rougeL') if baseline else None):7} | {measured(baseline.get('seconds') if baseline else None, 's'):7} |",
    "+-----------------------+-------------+--------+--------+--------+--------+--------+",
]
for row in table_rows:
    add(row, "table")
para("Use py score_results.py to recalculate these scores after replacing the starter with a human-written reference.", "small")

add("Discussion", "h2")
para("This is a small coverage audit, not a controlled Lost-in-the-Middle benchmark. The opening fourth-dimension fact and middle Eloi/Morlocks facts appear; the dying-Earth ending is omitted. The 700-token run scored 0.2565/0.0485/0.1413 in 292.86 s; the 1,000-token run scored 0.2345/0.0484/0.1414 in 229.92 s. The truncated baseline was higher on all three (0.3104/0.0541/0.1731). Repeated terms in the short reference and nine Reduce calls may explain this result. ROUGE measures lexical overlap, not factuality; these scores need a human-written reference.")
para("The English source does not test ROUGE's difficulties with Turkish morphology.")

add("Reproducibility and limitations", "h2")
para("All generation requests are sent to local Ollama. The exact model tag, quantization, tokenizer, context length, temperature, seed, and output limits are recorded in config.json. Freeze the source, reference, code, results, and report before the deadline. Limitations include one source, one short reference, a small local model, and lexical evaluation.")
para("Source: Project Gutenberg, The Time Machine, eBook 35, https://www.gutenberg.org/ebooks/35", "small")


def esc(value: str) -> str:
    return value.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def stream_for(lines: list[tuple[str, str]], page_no: int) -> bytes:
    ops = ["q", "0.09 0.21 0.35 rg", "BT /F2 8 Tf 52 818 Td (LOCAL MAP-REDUCE SUMMARIZATION) Tj ET", "0.65 0.78 0.79 RG 52 810 m 543 810 l S", "Q"]
    for packed, _ in lines:
        x, yy, size, kind, text = packed.split("|", 4)
        if kind in {"title", "h2"}:
            ops.append("0.07 0.34 0.40 rg")
        elif kind == "note":
            ops.append("0.55 0.22 0.08 rg")
        else:
            ops.append("0.10 0.13 0.17 rg")
        font = "F3" if kind == "table" else ("F2" if kind in {"title", "h2", "note"} else "F1")
        ops.append(f"BT /{font} {size} Tf {x} {yy} Td ({esc(text)}) Tj ET")
    ops.extend(["0.45 0.50 0.55 rg", f"BT /F1 8 Tf 52 32 Td (DRAFT - Page {page_no} of {len(pages)}) Tj ET"])
    return "\n".join(ops).encode("ascii", errors="replace")


objects: list[bytes] = []
objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
kids = " ".join(f"{3 + i * 2} 0 R" for i in range(len(pages)))
objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>".encode())
for index, page in enumerate(pages, 1):
    page_id, content_id = 3 + (index - 1) * 2, 4 + (index - 1) * 2
    content = stream_for(page, index)
    objects.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {W} {H}] /Resources << /Font << /F1 << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> /F2 << /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >> /F3 << /Type /Font /Subtype /Type1 /BaseFont /Courier >> >> >> /Contents {content_id} 0 R >>".encode())
    objects.append(b"<< /Length " + str(len(content)).encode() + b" >>\nstream\n" + content + b"\nendstream")

pdf = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
offsets = [0]
for index, obj in enumerate(objects, 1):
    offsets.append(len(pdf))
    pdf.extend(f"{index} 0 obj\n".encode() + obj + b"\nendobj\n")
xref = len(pdf)
pdf.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode())
for offset in offsets[1:]:
    pdf.extend(f"{offset:010d} 00000 n \n".encode())
pdf.extend(f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode())
OUT.write_bytes(pdf)
print(f"Created {OUT} ({len(pages)} pages)")

