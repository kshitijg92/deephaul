"""Compare two parity_dump.py outputs (pre-change tree vs dh-0.3 worktree) game by game.

usage: parity_compare.py OLD.json NEW.json

Exits non-zero unless the prompt-asset hashes and every per-game record (state hashes, chains, haul,
outcome, logged-field and prompt-length mismatch counts) are equal and no game has a mismatch.
"""
import json
import sys

old, new = (json.load(open(p)) for p in sys.argv[1:3])
ok = True
for key in ("rules_pilot_sha", "step_txt_sha", "actions_txt_sha"):
    same = old[key] == new[key]
    ok &= same
    print(f"{key}: {old[key][:16]} {'==' if same else '!='} {new[key][:16]}")
ga, gb = ({g["tag"]: g for g in d["games"]} for d in (old, new))
ok &= ga.keys() == gb.keys()
differ = [t for t in ga if ga[t] != gb.get(t)]
mismatched = [t for t, g in gb.items() if sum(g.get("mismatch", {}).values()) or sum(g.get("len_mismatch", {}).values())
              or g.get("haul_match") is False or g.get("refused")]
ok &= not differ and not mismatched
by = {}
for g in gb.values():
    b = by.setdefault(g["arm"], [0, 0])
    b[0] += 1
    b[1] += g["calls"]
print("games per arm (games, calls):", json.dumps(by))
print(f"games {len(ga)}; differing between trees: {len(differ)}; with a mismatch against the logs: {len(mismatched)}")
sys.exit(0 if ok else 1)
