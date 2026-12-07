"""Re-run every replay of an export through the export's own engine copy; exit 1 on any mismatch.

usage: python -I -B check_replays.py EXPORT_DIR
Only EXPORT_DIR/engine is on the import path, so this checks the engine files the site ships, not the repo's.
For every game in replays/*.dhz, highlight_replays/*.json, round2/*.dhz and cards/*.json: start from the seed, step
each frame's action through play_adapter.act, and compare tick, pos, fuel, hull, credits, cargo, tiers and outcome
after every call, then the final haul and outcome with the game header. Reads only those public fields.
"""
import gzip
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
sys.path.insert(0, str(root / 'engine'))
import play_adapter as P  # noqa: E402

KEYS = ('tick', 'pos', 'fuel', 'hull', 'credits', 'cargo', 'tiers', 'outcome')


def games(path):
    data = path.read_bytes()
    d = json.loads(gzip.decompress(data) if path.suffix == '.dhz' else data)
    if 'games' in d:
        return [(f'{path.name}:{k}', d['seed'], g) for k, g in d['games'].items()]
    return [(path.name, d['seed'], d)]


def run(name, seed, g):
    st, _ = P.new_game(int(seed))
    for fr in g['frames']:
        st, _receipt, _obs = P.act(st, fr['action'])
        rig = st.rig
        got = dict(tick=st.tick, pos=[rig.x, rig.y], fuel=rig.fuel, hull=rig.hull, credits=rig.credits,
                   cargo=list(rig.cargo), tiers=list(rig.tiers), outcome=st.outcome)
        bad = [k for k in KEYS if got[k] != fr[k]]
        if bad:
            return f'{name} frame {fr["i"]}: {bad}'
    if P.haul(st) != g['haul'] or st.outcome != g['outcome']:
        return f'{name}: final {st.outcome} {P.haul(st)} vs {g["outcome"]} {g["haul"]}'
    return None


fails, n, steps = [], 0, 0
for pattern in ('replays/*.dhz', 'highlight_replays/*.json', 'round2/*.dhz', 'cards/*.json'):
    for path in sorted(root.glob(pattern)):
        if path.name == 'index.json':
            continue
        for name, seed, g in games(path):
            n += 1
            steps += len(g['frames'])
            err = run(name, seed, g)
            if err:
                fails.append(err)
print(f'replay check: {n} games, {steps} calls, {len(fails)} mismatches {fails[:5]}')
sys.exit(1 if fails or not n else 0)
