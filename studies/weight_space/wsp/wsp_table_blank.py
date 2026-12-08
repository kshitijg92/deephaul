"""WSP blank-arm readout. usage: wsp_table_blank.py VAL.jsonl IMPORT.txt AUDIT.txt
Label on the 8 extra sampled episodes per validation seed (512 games), against the trained 8x clone measured in the same CPU chain."""
import json, sys
from collections import Counter
import os
CLONE = int(os.environ["WSP_CLONE_CPU"])   # the clone's X in the CPU null test (data/cpu/clone_val.jsonl), fixed before the session
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
E = [r for r in rows if r["type"] == "episode"]
def stats(E):
    n = len(E)
    return (f"arrived {sum(e['outcome'] == 'arrived' for e in E)} of {n}; mean haul {sum(e['haul'] for e in E) / n:,.1f}; "
            f"deepest row {sum(e['max_row'] for e in E) / n:.1f}; shield 2: {sum(e['tiers'][3] >= 2 for e in E)}; row 81+: "
            f"{sum(e['max_row'] >= 81 for e in E)}; outcomes {dict(Counter(e['outcome'] for e in E).most_common())}")
print("import:", open(sys.argv[2]).read().strip()[-600:])
print("audit:\n" + open(sys.argv[3]).read().strip())
for m in ("primary", "greedy"):
    print(f"{m}: {stats([e for e in E if e['mode'] == m])}")
X = [e for e in E if e["mode"].startswith("sample")]
print(f"8 extra samples (labelled): {stats(X)}")
x = sum(e["outcome"] == "arrived" for e in X)
lab = ("the programmed untrained network beats the trained clone" if x >= 2 * CLONE else "the programmed untrained network is below the trained clone" if x <= CLONE // 2 else "the programmed untrained network is about the trained clone's level")
print(f"X = {x} of 512 (trained clone on CPU {CLONE}; bars >= {2 * CLONE} beats, <= {CLONE // 2} below)\nREADING: {lab}")
