#!/usr/bin/env python3
"""Recompute the published DeepHaul results table from the game logs, and compare.

    python pilot/rescore.py --data PATH     PATH is a local copy of the log dataset (the folder that holds logs/)
    python pilot/rescore.py --download      fetch the dataset (kshgupta1/deephaul-logs on Hugging Face) first;
                                            needs huggingface_hub

What it does:
  1. Loads results/site_data/export_site_data.py, the script that builds the table, and points it at the dataset.
     No scoring logic is repeated here.
  2. Drops what depends on the machine or the day: input file paths and hashes, the timestamp, replay links.
  3. Compares every remaining value with results/published_table.json and prints the leaderboard.

Exit status 0: every value is identical. Exit status 1: at least one value differs (the first ones are listed).

Options:
  --out DIR         keep site_data.json, published_table.json and LEADERBOARD.md in DIR
  --check-files     first verify the dataset files against the dataset's MANIFEST.tsv (sha256)
  --write-reference (maintainers) write results/published_table.json and results/LEADERBOARD.md
"""
import argparse
import hashlib
import importlib.util
import json
import os
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
EXPORTER = REPO / 'results/site_data/export_site_data.py'
REFERENCE = REPO / 'results/published_table.json'
LEADERBOARD = REPO / 'results/LEADERBOARD.md'
# The dataset's Hugging Face id (https://huggingface.co/datasets/kshgupta1/deephaul-logs); DEEPHAUL_LOGS_REPO or
# --repo-id point elsewhere.
DATASET = os.environ.get('DEEPHAUL_LOGS_REPO', 'kshgupta1/deephaul-logs')
TABLE_FILES = ['logs/*/summary.jsonl', 'logs/*/*.calls.jsonl', 'logs/*/*.advisor.jsonl', 'logs/*/seeds.txt',
               'logs/replay_exam/*.jsonl', 'logs/replay_exam2/*.jsonl', 'MANIFEST.tsv']


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def download(repo_id, revision, dest):
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        sys.exit('The download needs the huggingface_hub package (pip install huggingface_hub).\n'
                 f'Or fetch it yourself: git clone https://huggingface.co/datasets/{repo_id}\n'
                 'and pass the folder with --data.')
    print(f'Downloading {repo_id} into {dest} (everything but the probe files, about 0.8 GB) ...')
    return Path(snapshot_download(repo_id=repo_id, repo_type='dataset', revision=revision,
                                  local_dir=str(dest), allow_patterns=TABLE_FILES))


def logs_dir(data):
    for cand in (data / 'logs', data):
        if (cand / 'R2' / 'summary.jsonl').is_file():
            return cand
    sys.exit(f'{data}: no logs/R2/summary.jsonl here. Pass the dataset folder (the one that holds logs/).')


def check_files(root):
    manifest = root / 'MANIFEST.tsv'
    if not manifest.is_file():
        sys.exit(f'--check-files: {manifest} not found')
    seen = bad = absent = 0
    with manifest.open() as fh:
        next(fh)
        for line in fh:
            rel, size, _lines, digest = line.rstrip('\n').split('\t')
            path = root / rel
            if not path.is_file():
                absent += 1          # a partial download (for example without probe files) is fine
                continue
            h = hashlib.sha256()
            with path.open('rb') as f:
                for block in iter(lambda: f.read(1 << 20), b''):
                    h.update(block)
            seen += 1
            if h.hexdigest() != digest or path.stat().st_size != int(size):
                bad += 1
                print(f'  differs from MANIFEST.tsv: {rel}')
    print(f'Files checked against MANIFEST.tsv: {seen - bad} identical, {bad} different, {absent} not present locally.')
    if bad:
        sys.exit(1)


def export(logs):
    """Run the table export on the dataset. Replay links need the website's files; an empty stand-in is used."""
    exp = load(EXPORTER, 'dh_export_site_data')
    with tempfile.TemporaryDirectory() as stub:
        stub = Path(stub)
        (stub / 'replays').mkdir()
        (stub / 'replays/index.json').write_text('[]\n')
        (stub / 'highlights.json').write_text('[]\n')
        exp.PILOT, exp.CODE, exp.SITE = logs, REPO / 'pilot', stub
        return exp.build()


def published_table(data):
    """The part of the export that does not depend on the machine or the day."""
    def setup(s):
        s = dict(s)
        s['games'] = [{k: v for k, v in g.items() if k != 'replay'} for g in s['games']]
        return s
    m = data['meta']
    return {
        'schema_version': data['schema_version'],
        'map_sets': data['map_sets'],
        'setups': [setup(s) for s in data['setups']],
        'bots': {k: setup(v) for k, v in sorted(data['bots'].items())},
        'matrix': data['matrix'],
        'rows': {'read': m['rows_read'], 'included': m['rows_included'], 'excluded': m['rows_excluded'],
                 'exclusions_by_reason': dict(sorted(m['exclusions_by_reason'].items()))},
        'definitions': m['definitions'],
    }


def canonical(table):
    return json.dumps(table, sort_keys=True, ensure_ascii=False, allow_nan=False)


def reference_text(table):
    # One setup per line keeps the file small enough to read in a diff.
    head = {k: v for k, v in table.items() if k not in ('setups', 'bots', 'matrix')}
    out = ['{']
    for k, v in head.items():
        out.append(f' {json.dumps(k)}: {json.dumps(v, ensure_ascii=False, sort_keys=True)},')
    out.append(' "setups": [')
    out.append(',\n'.join('  ' + json.dumps(s, ensure_ascii=False, sort_keys=True) for s in table['setups']))
    out.append(' ],')
    out.append(' "bots": {')
    out.append(',\n'.join(f'  {json.dumps(k)}: ' + json.dumps(v, ensure_ascii=False, sort_keys=True)
                          for k, v in table['bots'].items()))
    out.append(' },')
    out.append(' "matrix": ' + json.dumps(table['matrix'], ensure_ascii=False, sort_keys=True))
    out.append('}')
    return '\n'.join(out) + '\n'


def differences(a, b, path='', out=None, limit=20):
    out = [] if out is None else out
    if len(out) >= limit:
        return out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append(f'{path}/{k}: only in the {"reference" if k in b else "recomputed table"}')
            else:
                differences(a[k], b[k], f'{path}/{k}', out, limit)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f'{path}: {len(a)} items recomputed, {len(b)} in the reference')
        for i, (x, y) in enumerate(zip(a, b)):
            differences(x, y, f'{path}[{i}]', out, limit)
    elif a != b or type(a) is not type(b):
        out.append(f'{path}: recomputed {a!r}, reference {b!r}')
    return out


def leaderboard(table):
    def fmt(x):
        if x['mean'] is None:
            return 'n/a'
        return f"{x['mean']:.3f}" + (f" ± {x['se']:.3f}" if x['se'] is not None else '')
    lines = ['# DeepHaul leaderboard', '',
             'Mean Haul / UB_market over the maps of a round (each map has equal weight; repeat games are averaged',
             'within a map first), ± one standard error. Written by `python pilot/rescore.py`; the numbers are those of',
             '`results/published_table.json`. "Maps" and "Games" below 16 or below a multiple of 16 mark an incomplete',
             'cohort.', '']
    titles = {'R2': 'Round 2 (16 maps, sealed before any model played; now opened)',
              'R1': 'Round 1 (16 development maps)'}
    for rnd in ('R2', 'R1'):
        rows = [s for s in table['setups'] if s['round'] == rnd]
        if rnd in table['bots']:
            rows.append(table['bots'][rnd])
        rows.sort(key=lambda s: (-(s['haul_over_ub']['mean'] if s['haul_over_ub']['mean'] is not None else -1), s['id']))
        lines += [f'## {titles[rnd]}', '',
                  '| # | Setup | Maps | Games | Arrived | Haul / UB_market | Mean Haul |',
                  '|---:|---|---:|---:|---:|---:|---:|']
        for i, s in enumerate(rows, 1):
            haul = 'n/a' if s['haul']['mean'] is None else f"{s['haul']['mean']:,.0f}"
            lines.append(f"| {i} | {s['display_name']} | {s['n_maps']} | {s['n_games']} | {s['n_arrived']} | "
                         f"{fmt(s['haul_over_ub'])} | {haul} |")
        lines.append('')
    r = table['rows']
    lines += [f"Rows read from the summary files: {r['read']}; games in the table: {r['included']}; rows left out: "
              f"{r['excluded']} (" + ', '.join(f'{k} {v}' for k, v in r['exclusions_by_reason'].items()) + ').', '']
    return '\n'.join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument('--data', type=Path, help='local copy of the dataset')
    src.add_argument('--download', action='store_true', help='fetch the dataset from Hugging Face')
    p.add_argument('--repo-id', default=DATASET, help=f'dataset id on Hugging Face (default {DATASET})')
    p.add_argument('--revision', default=None, help='dataset revision (tag, branch or commit)')
    p.add_argument('--dest', type=Path, default=Path('deephaul_logs'), help='where --download puts the files')
    p.add_argument('--out', type=Path, help='keep the recomputed files in this folder')
    p.add_argument('--check-files', action='store_true')
    p.add_argument('--write-reference', action='store_true')
    args = p.parse_args()

    root = download(args.repo_id, args.revision, args.dest) if args.download else args.data
    logs = logs_dir(root.resolve())
    if args.check_files:
        check_files(logs.parent)
    data = export(logs)
    table = published_table(data)
    board = leaderboard(table)
    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        out = args.out or Path(tmp)
        out.mkdir(parents=True, exist_ok=True)
        (out / 'site_data.json').write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
        (out / 'published_table.json').write_text(reference_text(table))
        (out / 'LEADERBOARD.md').write_text(board)
    if args.write_reference:
        REFERENCE.parent.mkdir(exist_ok=True)
        REFERENCE.write_text(reference_text(table))
        LEADERBOARD.write_text(board)
        print(f'Wrote {REFERENCE} and {LEADERBOARD}')
    print(board)
    if not REFERENCE.is_file():
        sys.exit(f'{REFERENCE} not found; nothing to compare with')
    ref_bytes = REFERENCE.read_bytes()
    ref = json.loads(ref_bytes)
    n_games = sum(len(s['games']) for s in table['setups']) + sum(len(b['games']) for b in table['bots'].values())
    if canonical(table) == canonical(ref):
        print(f"MATCH: {len(table['setups'])} model setups and {len(table['bots'])} bot rows, {n_games} games; every "
              f'value is identical to results/published_table.json (sha256 {hashlib.sha256(ref_bytes).hexdigest()[:16]}...).')
    else:
        ok = False
        print('DIFFERENT from results/published_table.json. First differences:')
        for d in differences(table, ref):
            print('  ' + d)
    if board != LEADERBOARD.read_text():
        ok = False
        print('The recomputed leaderboard text differs from results/LEADERBOARD.md.')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
