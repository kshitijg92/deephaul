"""Write the Play page's three recorded-game fixtures: only public recorded fields, each call verified through the
exported dh-0.3 adapter.

usage: python -I -B play_fixtures.py --engine DIR --replays DIR --out DIR
  --engine   folder with play_adapter.py and deephaul/ (the export's engine/)
  --replays  folder with mapNN_<seed>.dhz (the export's replays/)
  --out      folder for heat-map15.json, items-map15.json and return-map1.json
Was the site's play/tools/public_replays_step3.py, which read the old site folder through the vendor link.
No model notes, prompts, reasoning or hidden engine state are written or printed.
"""
import argparse
import gzip
import json
import sys
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--engine', required=True)
ap.add_argument('--replays', required=True, type=Path)
ap.add_argument('--out', required=True, type=Path)
args = ap.parse_args()
FIELDS = ('i', 'action', 'valid', 'error', 'tick', 'pos', 'fuel', 'hull', 'credits', 'cargo', 'tiers', 'outcome')
sys.path.insert(0, args.engine)
import play_adapter  # noqa: E402

args.out.mkdir(parents=True, exist_ok=True)
for map_number, name, player, count in [(15, 'heat-map15', 'bot', 243), (15, 'items-map15', 'codex', 53), (1, 'return-map1', 'codex', 40)]:
    source = next(args.replays.glob(f'map{map_number:02d}_*.dhz'))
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
    (args.out / (name + '.json')).write_text(json.dumps(public, separators=(',', ':')) + '\n')
    print(f'{name}: {len(frames)} recorded calls verified')
