"""Save the exact excerpt used by the short live demonstration."""
import json
from pathlib import Path

import truststore
from transformers import AutoTokenizer

truststore.inject_into_ssl()

ROOT = Path(__file__).resolve().parent
config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
source = (ROOT / config["source_path"]).read_text(encoding="utf-8")
tokenizer = AutoTokenizer.from_pretrained(config["tokenizer"])
source_ids = tokenizer.encode(source, add_special_tokens=False)
excerpt = tokenizer.decode(source_ids[:2400])
destination = ROOT / "data" / "live_excerpt.txt"
destination.write_text(excerpt, encoding="utf-8")
metadata = {"source_tokens": len(source_ids), "source_characters": len(source),
            "tokenizer": config["tokenizer"], "excerpt_tokens": 2400}
(ROOT / "data" / "source_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
print(f"Wrote the exact {len(tokenizer.encode(excerpt, add_special_tokens=False))}-token excerpt to {destination}")
print(f"Full source token count: {len(source_ids)}")

