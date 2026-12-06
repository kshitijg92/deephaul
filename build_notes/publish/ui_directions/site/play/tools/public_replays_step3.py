"""Extract only public recorded fields; verify via the packaged dh-0.3 adapter.
Run with PYTHONDONTWRITEBYTECODE=1 and the repository's NumPy-enabled Python.
No model notes, prompts, reasoning or hidden engine state are written or printed.
"""
from pathlib import Path
import gzip
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ('i', 'action', 'valid', 'error', 'tick', 'pos', 'fuel', 'hull', 'credits', 'cargo', 'tiers', 'outcome')
sys.path.insert(0, str((ROOT.parent / 'vendor/engine.zip').resolve()) + '/engine')
import play_adapter

for map_number, name, player, count in [(15, 'heat-map15', 'bot', 243), (15, 'items-map15', 'codex', 53), (1, 'return-map1', 'codex', 40)]:
    source = next((ROOT.parent / 'vendor/replays').glob(f'map{map_number:02d}_*.dhz'))
    recording = json.loads(gzip.decompress(source.read_bytes()))
    frames = [{key: frame[key] for key in FIELDS} for frame in recording['games'][player]['frames'][:count]]
    public = {'seed': str(recording['seed']), 'map': recording['map'], 'player': player, 'frames': frames}
    state, observation = play_adapter.new_game(int(public['seed']))
    for frame in frames:
        state, receipt, observation = play_adapter.act(state, frame['action'])
        status = observation['status']
        for key in ('tick', 'pos', 'fuel', 'hull', 'credits', 'outcome'):
            assert status[key] == frame[key], (name, frame['i'], key)
        assert receipt['ok'] == frame['valid'], (name, frame['i'], 'valid')
    (ROOT / 'data' / (name + '.json')).write_text(json.dumps(public, separators=(',', ':')) + '\n')
    print(f'{name}: {len(frames)} recorded calls verified')
