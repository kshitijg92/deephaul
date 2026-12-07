"""Verify the canonical bytes without generating maps or playing games."""
import hashlib
import re
from pathlib import Path

base = Path(__file__).resolve().parents[1]
seeds = [int(s) for s in (base / "seeds.txt").read_text().splitlines()]
salt = (base / "salt.txt").read_text().strip()
assert len(seeds) == len(set(seeds)) == len({str(s)[:7] for s in seeds}) == 16
assert all(2**40 <= s < 2**64 and s & (1 << 62) for s in seeds)
assert re.fullmatch(r"[0-9a-f]{32}", salt)
payload = ("".join(f"{s}\n" for s in sorted(seeds)) + salt).encode("ascii")
actual = hashlib.sha256(payload).hexdigest()
expected = (base / "COMMITMENT.txt").read_text().strip()
assert actual == expected, (actual, expected)
print("Verified SHA-256:", actual)
