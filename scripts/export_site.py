#!/usr/bin/env python3
"""Export the data the DeepHaul website needs from this repo and the game logs. The only place where the site gets
data from the benchmark; the site imports a run with its tools/build/import_export.py.

usage: python scripts/export_site.py --out DIR [--logs DIR] [--only PARTS] [--check DIR]
  --out DIR     where to write the export; must not exist, or be empty, and must be outside this repo. The export is
                built in a temporary folder next to DIR and renamed at the end; on failure nothing is written to DIR.
  --logs DIR    game logs (default: DH_RUNS, else <repo>/runs_build/pilot).
  --only PARTS  comma-separated subset of: engine, replays, highlights, round2, results, race, play, rules, text.
                Parts that others need are built anyway (in the temporary folder) but only the named ones are kept.
  --check DIR   build a fresh export (in a temporary folder) and compare it file by file with DIR, which must hold an
                earlier export; exit 1 on any difference. DIR is not changed. With --check, --out is not needed.

Outputs (site path in brackets; see the site's import_export.py):
  engine/, engine.zip, parity-fixtures.zip   the dh-0.3 engine allow-list with play_adapter.py; the parity package
                                             (engine, the 16 Round 1 replay files as JSON, native reference values,
                                             tests/parity_check.py)                                [export/]
  replays/        the 16 Round 1 maps x 4 players (Astra, Opus, Fable, scripted bot), .dhz + index.json  [export/]
  highlight_replays/, highlights.json        the highlight reel's games outside the catalog; the site's highlight
                                             list (results/highlights/site_highlights.json)       [export/]
  round2/, cards/ the Round 2 catalog (16 maps x 9 players) and the highlight-card games  [watch/data/round2, cards]
  results/        the 13 results-packet JSON files the landing page loads                 [home/data/]
  packet/figures.json  the results packet's figures (the landing build and check read kit_proposals)  [export/packet/]
  race/race_map13.json the landing race (GPT-6.2 Astra and Fable on Round 1 map 13)       [home/data/]
  race/race_map15.json the earlier landing race (Opus and Fable on Round 1 map 15)       [home/data/]
  play/           the Play page's three recorded fixtures                                 [play/data/]
  rules.js, rules.json  the public game numbers                                          [shared/]
  text/how-to-play.md, text/RULES_dh03.md                                                 [export/text/]
  MANIFEST.json   benchmark commit, engine version, sha256 of the inputs, of every output (with its site path) and
                  of the export scripts                                                   [export/]

Rules it keeps: deterministic (fixed zip timestamps and order; two runs give the same bytes); game logs are read
through the lexical projection of results/packet/watch_r2/build_tools/projjson.py, so only the frame fields (and the
visible notes and journal entries that the deployed Round 1 files carry) are decoded, never reason, raw or meta; every
replay is re-played against its log while it is built and again through the exported engine copy afterwards
(export_site/check_replays.py); a leak scan over the output checks field names (no reason, reasoning or thinking
field) and the personal-data and key patterns of pilot/make_play_package.py; it never writes into this repo.
"""
import argparse
import contextlib
import gzip
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[1]
HELP = Path(__file__).resolve().parent / 'export_site'
TOOLS = REPO / 'results/packet/watch_r2/build_tools'
PACKET = REPO / 'results/packet'
PARTS = ('engine', 'replays', 'highlights', 'round2', 'results', 'race', 'play', 'rules', 'text')
# engine and replays go together: the engine's schema list comes from the catalog replays, and every replay is checked
# through the exported engine
NEEDS = {'race': ('engine',), 'play': ('engine',), 'rules': ('engine',), 'round2': ('engine',), 'highlights': ('engine',),
         'engine': ('replays',), 'replays': ('engine',)}
ZIP_TIME = (2026, 11, 26, 0, 0, 0)
RESULTS = ('advice_note.json', 'archetypes.json', 'effort_lines.json', 'fable_deadline.json', 'findings.json',
           'findings.provenance.json', 'heat_gate.json', 'highlight_card_plenty.json', 'highlight_card_sonnet_risk.json',
           'highlight_card_tick3000.json', 'landing_decisions.json', 'money_time.json', 'release_chart.json')
SITE_PATH = [('engine/', 'export/engine/'), ('engine.zip', 'export/engine.zip'),
             ('parity-fixtures.zip', 'export/parity-fixtures.zip'), ('replays/', 'export/replays/'),
             ('highlight_replays/', 'export/highlight_replays/'), ('highlights.json', 'export/highlights.json'),
             ('round2/', 'watch/data/round2/'), ('cards/', 'watch/data/cards/'), ('results/', 'home/data/'),
             ('packet/', 'export/packet/'), ('race/', 'home/data/'), ('play/', 'play/data/'), ('rules.js', 'shared/rules.js'),
             ('rules.json', 'shared/rules.json'), ('text/', 'export/text/'), ('MANIFEST.json', 'export/MANIFEST.json')]
REDACT = re.compile(r"\breq_[A-Za-z0-9]{8,}")          # pilot/make_highlight_package.py
NEVER_KEYS = {'reason', 'reasoning', 'thinking'}       # field names that must not appear anywhere in the output


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def write_zip(path, members):
    """members: [(name, bytes)]; fixed timestamps and attributes, sorted by name."""
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as z:
        for name, data in sorted(members):
            zi = zipfile.ZipInfo(name, date_time=ZIP_TIME)
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = 0o644 << 16
            z.writestr(zi, data)


def tree_files(d):
    return sorted(p for p in d.rglob('*') if p.is_file())


# ---- the parts ------------------------------------------------------------------------------------------------------
class Export:
    def __init__(self, tmp, logs):
        self.t = tmp
        self.logs = logs
        os.environ['DH_RUNS'] = str(logs)          # dhlib reads it on import
        sys.path.insert(0, str(TOOLS))
        sys.path.insert(0, str(REPO / 'pilot'))
        sys.path.insert(0, str(REPO))
        import dhlib
        import projjson
        import prove_r1
        with contextlib.redirect_stdout(io.StringIO()):
            import make_play_package as MP
        self.L, self.J, self.R1, self.MP = dhlib, projjson, prove_r1, MP
        self.inputs = {}
        self.schemas = None

    def note_input(self, p):
        self.inputs[str(Path(p).resolve().relative_to(REPO)) if REPO in Path(p).resolve().parents else
                    'logs/' + str(Path(p).resolve().relative_to(self.logs.resolve()))] = self.L.sha256_file(p)

    # replays: the Round 1 catalog, as the deployed files (frames carry the visible notes[:2000])
    def replays(self):
        L, R1, MP = self.L, self.R1, self.MP
        V = MP.V
        loaded = set()
        cached = V._load
        orig = cached.__wrapped__ if hasattr(cached, '__wrapped__') else cached
        if hasattr(orig, 'cache_clear'):
            orig.cache_clear()
        replay = L.replay

        def rec_replay(folder, tag, *a, **k):           # note the call logs the catalog reads
            self.note_input(L.PILOT / folder / f'{tag}.calls.jsonl')
            return replay(folder, tag, *a, **k)

        def rec(name):                                 # make_play_package.main: the schema files the engine loads
            n = V._IDS.get(name, name)
            if n.startswith('deephaul.') and n.endswith('/0.2'):
                n = n[len('deephaul.'):-len('/0.2')]
            loaded.add(n if n.endswith('.schema.json') else n + '.schema.json')
            return orig(name)
        V._load, L.replay = rec, rec_replay
        try:
            games = R1.catalog('notes')
        finally:
            V._load, L.replay = cached, replay
        for sub in ('R1v03', 'R1exp_v03'):
            self.note_input(L.PILOT / sub / 'summary.jsonl')
        self.schemas = sorted(loaded)
        out = self.t / 'replays'
        out.mkdir()
        index, self.catalog_json = [], {}
        for i, s in enumerate(R1.SEEDS):
            name = f'map{i + 1:02d}_{s}'
            js = L.map_file(s, i + 1, games[s])
            self.catalog_json[f'{name}.json'] = js
            (out / f'{name}.dhz').write_bytes(L.dhz(js))
            index.append(dict(map=i + 1, seed=str(s), file=f'{name}.json',
                              results={k: dict(player=g['player'], outcome=g['outcome'], haul=g['haul'])
                                       for k, g in games[s].items()}))
        self.catalog_index = json.dumps(index, indent=1).encode()
        (out / 'index.json').write_bytes(self.catalog_index)
        log(f'replays: {len(index)} maps, {sum(len(g) for g in games.values())} games')

    def engine(self):
        MP = self.MP
        eng = self.t / 'engine'
        files = [REPO / 'deephaul/__init__.py'] + sorted((REPO / 'deephaul/core').glob('*.py')) + \
                [REPO / 'deephaul/schemas' / n for n in ['__init__.py', 'validate.py'] + self.schemas]
        for p in files:
            d = eng / p.relative_to(REPO)
            d.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, d)
            self.note_input(p)
        (eng / 'play_adapter.py').write_text(MP.ADAPTER)
        members = [('engine/' + str(p.relative_to(eng)), p.read_bytes()) for p in tree_files(eng)]
        write_zip(self.t / 'engine.zip', members)
        # parity package: as make_play_package's staging folder (without SPEC.md and rules/)
        man = {name: sha(data) for name, data in members}
        sys.path.insert(0, str(eng))
        import play_adapter as P
        import numpy as np
        ref = []
        for s in self.R1.SEEDS:
            st, obs = P.new_game(s)
            ref.append(dict(seed=str(s), map_sha256=sha(json.dumps(P.reveal(st), separators=(',', ':')).encode()),
                            first_obs_sha256=sha(json.dumps(obs, sort_keys=True, separators=(',', ':')).encode())))
        native = json.dumps(dict(
            how="map_sha256 = sha256 of json.dumps(play_adapter.reveal(new_game(seed)[0]), separators=(',', ':')); "
                "first_obs_sha256 = sha256 of json.dumps(new_game(seed)[1], sort_keys=True, separators=(',', ':'))",
            python=sys.version.split()[0], numpy=np.__version__, seeds=ref), indent=1).encode()
        parity = members + [('replays/' + n, b) for n, b in self.catalog_json.items()] + \
            [('replays/index.json', self.catalog_index), ('reference/native_reference.json', native),
             ('reference/engine_manifest_sha256.json', json.dumps(man, indent=1).encode()),
             ('tests/parity_check.py', MP.PARITY.encode())]
        write_zip(self.t / 'parity-fixtures.zip', parity)
        log(f'engine: {len(members)} files; schemas {self.schemas}; parity package {len(parity)} files')

    # highlight_replays/: make_highlight_package.py's games, read through the projection
    def highlights(self):
        L, J, R1 = self.L, self.J, self.R1
        src = REPO / 'results/highlights/highlights.json'
        H = json.loads(src.read_text())
        self.note_input(src)
        keys = {**L.FRAME_KEYS, 'notes': True, 'journal': True}
        in_site = {('R1v03', 'codex', 'gpt-6.2-astra', None), ('R1v03', 'claude', 'claude-opus-5-5', None),
                   ('R1v03', 'claude', 'claude-fable-5-2', None), ('R1exp_v03', 'expert', None, None)}
        out = self.t / 'highlight_replays'
        out.mkdir()
        index, done = [], set()
        for h in H['highlights']:
            for p in h['players']:
                folder, tag = p['folder'], p['tag']
                _, row = L.summary_row(folder, tag)
                key = (folder, row['backend'], row['model'] if row['backend'] != 'expert' else None, row.get('hint') or None)
                site = key in in_site and row.get('think') in ('high', None) and int(row['seed']) in R1.SEEDS
                if (folder, tag) in done:
                    continue
                done.add((folder, tag))
                if site:
                    index.append(dict(highlight=h['id'], folder=folder, tag=tag, in_play_package=True, seed=str(row['seed'])))
                    continue
                g = self._replay_hl(folder, row, keys)
                name = f'{folder}__{tag}.json'
                (out / name).write_text(json.dumps(dict(
                    seed=str(row['seed']), folder=folder, tag=tag, model=row['model'], effort=row.get('think'),
                    hint=row.get('hint'), rules_version=row.get('rules_version'), player=p.get('name') or row['model'],
                    arm=p.get('arm'), **g), separators=(',', ':')))
                index.append(dict(highlight=h['id'], folder=folder, tag=tag, in_play_package=False, file=name,
                                  seed=str(row['seed']), frames=len(g['frames']), haul=g['haul'], outcome=g['outcome']))
        (out / 'index.json').write_text(json.dumps(index, indent=1))
        site_list = REPO / 'results/highlights/site_highlights.json'
        shutil.copyfile(site_list, self.t / 'highlights.json')
        self.note_input(site_list)
        log(f'highlights: {sum(not x["in_play_package"] for x in index)} replay files, {len(index)} index rows')

    def _replay_hl(self, folder, row, keys):
        L, J = self.L, self.J
        E = L.engine()
        path = L.PILOT / folder / f"{row['tag']}.calls.jsonl"
        self.note_input(path)
        rows = []
        with open(path, encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    r = J.project(line, keys)
                    L.check_frame_row(r)
                    rows.append(r)
        st = E.reset(int(row['seed']), E.make_config(variant='fog', rules_version='dh-0.3'))
        frames, bad = [], []
        for r in rows:
            st, _ = E.step(st, r['action'])
            got = L.state_of(st)
            if any(r[k] != got[k] for k in got):
                bad.append(r['i'])
            fr = dict(i=r['i'], action=r['action'], valid=bool(r.get('valid')), error=r.get('error'),
                      notes=REDACT.sub('req_[redacted]', (r.get('notes') or '')[:2000]), **got)
            if r.get('journal'):
                fr['journal'] = REDACT.sub('req_[redacted]', r['journal'][:2000])
            frames.append(fr)
        h = int(E.haul(st))
        if bad or h != row['haul']:
            raise SystemExit(f"replay mismatch {folder}/{row['tag']}: frames {bad[:3]} haul {h} vs {row['haul']}")
        return dict(frames=frames, haul=h, outcome=st.outcome, ticks=st.tick, calls=len(rows))

    # round2/ and cards/: the results-packet build tools, run in this process with their work folder pointed here
    def round2(self):
        import build_r2
        import build_highlights
        work = self.t / '_work'
        work.mkdir()
        self.L.SITE = self.t                           # build_highlights reads replays/index.json from the site folder
        argv = sys.argv
        try:
            for mod, args in ((build_r2, ['--out', str(work / 'round2')]),
                              (build_highlights, ['--out', str(work / 'cards'), '--catalog', str(work / 'round2')])):
                mod.WORK = work
                sys.argv = [mod.__file__, '--packet', str(PACKET)] + args
                with contextlib.redirect_stdout(io.StringIO()):
                    mod.main()
        finally:
            sys.argv = argv
        shutil.move(str(work / 'round2'), self.t / 'round2')
        shutil.move(str(work / 'cards'), self.t / 'cards')
        r2 = json.loads((work / 'checks/r2_build.json').read_text())
        for k, v in r2['call_logs_sha256'].items():
            self.inputs['logs/' + k] = v
        hb = json.loads((work / 'checks/highlights_build.json').read_text())
        for g in hb['games']:
            self.inputs[f"logs/{g['folder']}/{g['tag']}.calls.jsonl"] = g['call_log_sha256']
        shutil.rmtree(work)
        for p in [PACKET / 'figures.json', PACKET / 'findings.json', PACKET / 'landing_decisions.json',
                  *sorted(PACKET.glob('highlight_card_*.json')), self.logs / 'R2/seeds.txt']:
            self.note_input(p)
        log(f"round2: {len(r2['games'])} games; cards: {len(hb['games'])} replay files")

    def results(self):
        (self.t / 'results').mkdir()
        for n in RESULTS:
            shutil.copyfile(PACKET / n, self.t / 'results' / n)
            self.note_input(PACKET / n)
        (self.t / 'packet').mkdir()
        shutil.copyfile(PACKET / 'figures.json', self.t / 'packet/figures.json')
        self.note_input(PACKET / 'figures.json')
        log(f'results: {len(RESULTS)} files and packet/figures.json')

    def _helper(self, script, *args):
        r = subprocess.run([sys.executable, '-I', '-B', str(HELP / script), *map(str, args)], capture_output=True, text=True)
        if r.returncode:
            raise SystemExit(f'{script} failed:\n{r.stdout}{r.stderr}')
        log(r.stdout.strip())

    def race(self):
        for out, map_no, players in (('race_map13.json', 13, ('codex', 'fable')), ('race_map15.json', 15, ('opus', 'fable'))):
            self._helper('race.py', '--engine', self.t / 'engine', '--replays', self.t / 'replays',
                         '--out', self.t / 'race' / out, map_no, *players)

    def play(self):
        self._helper('play_fixtures.py', '--engine', self.t / 'engine', '--replays', self.t / 'replays',
                     '--out', self.t / 'play')

    def rules(self):
        self._helper('rules.py', '--engine', self.t / 'engine', '--out', self.t)

    def text(self):
        (self.t / 'text').mkdir()
        for src, dst in ((REPO / 'docs/HOW_TO_PLAY.md', 'how-to-play.md'), (REPO / 'pilot/RULES_dh03.md', 'RULES_dh03.md')):
            shutil.copyfile(src, self.t / 'text' / dst)
            self.note_input(src)
        log('text: 2 files')


# ---- checks ---------------------------------------------------------------------------------------------------------
PATTERNS = None


# The one field with such a name the site may carry: in the results packet's archetypes.json, a short editorial reason
# for each name candidate (written by the results packet, not by a model).
ALLOWED_FIELDS = {('results/archetypes.json', '$.cards[].name_candidates[].reason')}


def json_keys(obj, out, path='$'):
    """Key paths of every field whose name is in NEVER_KEYS."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in NEVER_KEYS:
                out.add(f'{path}.{k}')
            json_keys(v, out, f'{path}.{k}')
    elif isinstance(obj, list):
        for v in obj:
            json_keys(v, out, path + '[]')


def leak_scan(root, patterns):
    """Field names: no reason / reasoning / thinking key in any JSON (also inside .dhz, .js and zip members).
    Content: the personal-data and key patterns of make_play_package.py over every byte."""
    hits = []

    def scan(name, data):
        for pat in patterns:
            for m in re.finditer(pat, data, re.I):
                hits.append((name, 'pattern ' + pat.decode()))
        text = None
        if name.endswith('.json'):
            text = data
        elif name.endswith('.js') and b'window.DeepHaulRules=' in data:
            text = data.split(b'window.DeepHaulRules=', 1)[1].rstrip().rstrip(b';')
        if text is not None:
            found = set()
            json_keys(json.loads(text), found)
            for k in sorted(found):
                if (name, k) not in ALLOWED_FIELDS:
                    hits.append((name, 'field ' + k))
    for p in tree_files(root):
        rel = str(p.relative_to(root))
        data = p.read_bytes()
        if p.suffix == '.dhz':
            scan(rel[:-4] + '.json', gzip.decompress(data))
        elif p.suffix == '.zip':
            with zipfile.ZipFile(p) as z:
                for n in z.namelist():
                    scan(f'{rel}:{n}', z.read(n))
        else:
            scan(rel, data)
    return hits


def site_path(rel):
    for a, b in SITE_PATH:
        if rel == a or (a.endswith('/') and rel.startswith(a)):
            return b + rel[len(a):]
    raise KeyError(rel)


def manifest(ex, root):
    def git(*a):
        r = subprocess.run(['git', '-C', str(REPO), *a], capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else None
    commit = git('rev-parse', 'HEAD')
    tracked_changes = git('status', '--porcelain', '--untracked-files=no', '--', 'deephaul', 'pilot', 'results', 'docs',
                          'scripts')
    import tomllib
    version = tomllib.loads((REPO / 'pyproject.toml').read_text()).get('project', {}).get('version')
    outputs = {}
    for p in tree_files(root):
        rel = str(p.relative_to(root))
        outputs[rel] = dict(sha256=sha(p.read_bytes()), bytes=p.stat().st_size, site=site_path(rel))
    scripts = {str(p.relative_to(REPO)): sha(p.read_bytes()) for p in
               [Path(__file__).resolve(), *sorted(HELP.glob('*.py')), *sorted(TOOLS.glob('*.py'))]}
    return dict(benchmark_commit=commit, benchmark_tree_clean=not tracked_changes,
                engine=dict(package_version=version, rules_version='dh-0.3'),
                logs_default=ex.logs.resolve() == (REPO / 'runs_build/pilot').resolve(),
                inputs=dict(sorted(ex.inputs.items())), outputs=outputs, scripts=scripts)


def build(tmp, logs, parts):
    want = set(parts)
    todo = set(want)
    for p in list(want):
        todo |= set(NEEDS.get(p, ()))
    for p in list(todo):
        todo |= set(NEEDS.get(p, ()))
    ex = Export(tmp, logs)
    order = ['replays', 'engine', 'highlights', 'round2', 'results', 'race', 'play', 'rules', 'text']
    for p in order:
        if p in todo:
            getattr(ex, p)()
    # replay check through the exported engine, then drop the parts that were only needed by others
    if 'engine' in todo:
        r = subprocess.run([sys.executable, '-I', '-B', str(HELP / 'check_replays.py'), str(tmp)], capture_output=True,
                           text=True)
        log(r.stdout.strip())
        if r.returncode:
            raise SystemExit('replay check failed:\n' + r.stdout + r.stderr)
    owned = {'engine': ['engine', 'engine.zip', 'parity-fixtures.zip'], 'replays': ['replays'],
             'highlights': ['highlight_replays', 'highlights.json'], 'round2': ['round2', 'cards'],
             'results': ['results', 'packet'], 'race': ['race'], 'play': ['play'], 'rules': ['rules.js', 'rules.json'],
             'text': ['text']}
    for p in todo - want:
        for n in owned[p]:
            q = tmp / n
            shutil.rmtree(q) if q.is_dir() else q.unlink()
    hits = leak_scan(tmp, ex.MP.PATTERNS)
    if hits:
        for h in hits[:20]:
            log('LEAK', *h)
        raise SystemExit(f'leak scan: {len(hits)} hits')
    log('leak scan: 0 hits (field names reason/reasoning/thinking, one allow-listed editorial field; personal-data and key patterns)')
    m = manifest(ex, tmp)
    (tmp / 'MANIFEST.json').write_text(json.dumps(m, indent=1, sort_keys=True) + '\n')
    return m


def compare(a, b):
    fa = {str(p.relative_to(a)): p for p in tree_files(a)}
    fb = {str(p.relative_to(b)): p for p in tree_files(b)}
    diff = sorted(set(fa) ^ set(fb)) + sorted(n for n in set(fa) & set(fb) if fa[n].read_bytes() != fb[n].read_bytes())
    return len(fa), diff


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', type=Path)
    ap.add_argument('--logs', type=Path, default=Path(os.environ.get('DH_RUNS') or REPO / 'runs_build/pilot'))
    ap.add_argument('--only', default=','.join(PARTS))
    ap.add_argument('--check', type=Path)
    a = ap.parse_args()
    parts = [p for p in a.only.split(',') if p]
    if set(parts) - set(PARTS):
        ap.error(f'unknown parts {sorted(set(parts) - set(PARTS))}')
    if not a.logs.is_dir():
        ap.error(f'no game logs at {a.logs}')
    if a.check:
        with tempfile.TemporaryDirectory(prefix='dh_export_check_') as t:
            tmp = Path(t) / 'x'
            tmp.mkdir()
            build(tmp, a.logs, parts)
            n, diff = compare(tmp, a.check)
        print(f'check against {a.check}: {n} files, {len(diff)} differ{": " + ", ".join(diff[:20]) if diff else ""}')
        sys.exit(1 if diff else 0)
    if not a.out:
        ap.error('--out or --check is needed')
    out = a.out.resolve()
    if out == REPO or REPO in out.parents:
        ap.error('--out must be outside the benchmark repo')
    if out.exists() and any(out.iterdir()):
        ap.error(f'{out} exists and is not empty')
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix='.export_tmp_', dir=out.parent))
    try:
        m = build(tmp, a.logs, parts)
        if out.exists():
            out.rmdir()
        tmp.rename(out)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)
    print(f"export: {len(m['outputs'])} files in {out} (benchmark {str(m['benchmark_commit'])[:7]})")


if __name__ == '__main__':
    main()
