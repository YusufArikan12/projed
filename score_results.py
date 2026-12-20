"""Recompute ROUGE from saved summaries after revising the human reference."""
import hashlib
import json
from pathlib import Path

from rouge_score import rouge_scorer

ROOT = Path(__file__).resolve().parent
config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
results_path = ROOT / "outputs" / "results.json"
reference_path = ROOT / config["reference_path"]
results = json.loads(results_path.read_text(encoding="utf-8"))
reference = reference_path.read_text(encoding="utf-8").strip()
scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=False)

for run in results.get("runs", []):
    scores = scorer.score(reference, run["summary"])
    run["rouge"] = {key: round(value.fmeasure, 4) for key, value in scores.items()}

baseline = results.get("baseline")
if baseline:
    scores = scorer.score(reference, baseline["summary"])
    baseline["rouge"] = {key: round(value.fmeasure, 4) for key, value in scores.items()}

results["reference_path"] = str(reference_path.relative_to(ROOT))
results["reference_sha256"] = hashlib.sha256(reference.encode("utf-8")).hexdigest()
results_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"Updated ROUGE scores in {results_path}")
for run in results.get("runs", []):
    print(f"Chunk size {run['chunk_size']}: {run['rouge']}")
if baseline:
    print(f"Truncated baseline: {baseline['rouge']}")

