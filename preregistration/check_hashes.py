"""Recompute the hashes listed in HASHES.md (Addenda 6 and 8 are edited in one place each; see HASHES.md)."""
import hashlib
import re
from pathlib import Path

H = Path(__file__).resolve().parent
table = re.findall(r"^\| (.+?) \| .+? \| `([0-9a-f]{64})` \|", (H / "HASHES.md").read_text(), re.M)
plan = (H / "PREREG_PILOT.md").read_text()
parts = [plan.split(f"## Addendum {k}")[0] for k in (1, 2, 3)] + [plan]
texts = [p.rstrip() + "\n" for p in parts] + [p.read_text() for p in sorted(H.glob("PREREG_ADDENDUM*.md"))]
assert len(texts) == len(table) == 9
for (name, want), text in zip(table, texts):
    ok = hashlib.sha256(text.encode()).hexdigest() == want
    print("OK   " if ok else "EDITED" if "original text" in name else "DIFFERS", name)
