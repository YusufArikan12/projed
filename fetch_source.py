"""Download the public-domain Project Gutenberg text used for the demo."""
from pathlib import Path
from urllib.request import Request, urlopen
import truststore

# Use the Windows certificate store without disabling TLS verification.
truststore.inject_into_ssl()

URL = "https://www.gutenberg.org/cache/epub/35/pg35.txt"
DEST = Path(__file__).resolve().parent / "data" / "source.txt"
request = Request(URL, headers={"User-Agent": "LocalMapReduceClassProject/1.0"})
with urlopen(request, timeout=60) as response:
    text = response.read().decode("utf-8-sig", errors="replace")
start_marker = "*** START OF THE PROJECT GUTENBERG EBOOK"
end_marker = "*** END OF THE PROJECT GUTENBERG EBOOK"
if start_marker in text:
    text = text.split(start_marker, 1)[1]
    text = text.split("***", 1)[1] if "***" in text else text
if end_marker in text:
    text = text.split(end_marker, 1)[0]
text = text.strip()
DEST.parent.mkdir(parents=True, exist_ok=True)
DEST.write_text(text, encoding="utf-8")
print(f"Saved {len(text):,} characters to {DEST}")

