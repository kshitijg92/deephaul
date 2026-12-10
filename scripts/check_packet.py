#!/usr/bin/env python3
"""Compare the leaderboard numbers of the results packet (results/packet/) with the published table.

    python scripts/check_packet.py [--data DATA]

results/published_table.json is the table that `python pilot/rescore.py --data PATH` recomputes from the game logs.
This script reads the Round 2 rows of the packet files that repeat its numbers and compares each value at the
precision the packet prints it:
  findings.provenance.json  selected_rows, bot, chart_rows: mean, se, maps, games, arrived, game-1 mean
  findings.json             leaderboard.rows (score, _se) and chart.rows (mean, se), matched to the rows above by name
  figures.json              rank.rows, rank.rows_other_settings, rank.rows_with_notes: mean, se, maps, games, arrived
  effort_lines.json         round2[].levels[]: mean, se, maps, games, arrived
  release_cohort.json       round2.rows[]: score, se, arrived, games, score_game1, se_game1;
                            round1.rows[] and reference (game 1 on each map): score, se, maps, games, arrived
  release_chart.json        points[], annotations[] and reference, as round1.rows
With --data DATA (a copy of the log dataset, the folder that holds logs/), it also recomputes from the game logs:
  figures.json              rank.rows_with_notes rows whose games are outside the table's folders (R2_pplx_fullclock1):
                            mean, se, maps, games, arrived, outcomes
  release_cohort.json, release_chart.json   the Round 1 rows from R1api_parity: score, se, maps, games, arrived
  figures.json              effort_slopes.astra_low_versions: Round 2 game 2 and two-game means as scored, without the
                            unverifiable zero, and with the replay (R2_effort_rep2_fix: haul, share, calls, ticks)
  figures.json              replay.rows and the headline counts, from logs/replay_exam/*.jsonl
  money_time.json           departure_v2 (replay exam v2: yes answers and scored answers with the budget unchanged
                            and raised by 1,000 ticks, the median shift of the planned arrival and its range by
                            set, states, sets, models), from logs/replay_exam2/*.jsonl
  figures.json, landing_decisions.json, money_time.json   the counts of both exams where the replay texts quote them
  highlights/highlights.json   every card: each player's result (outcome, haul, ticks, calls, deepest row), every
                            key-fact value, the quoted text and the "why" value, from the summary and call logs
Every other number in the packet (Round 1 blocks, costs, timings, probe figures) is not checked here. Exit status 1
if any compared value differs.
"""
import argparse
import importlib.util
import json
import re
import statistics
import sys
import tempfile
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--data', type=Path, help='a copy of the log dataset (the folder that holds logs/)')
ARGS = ap.parse_args()
REPO = Path(__file__).resolve().parent.parent
PACKET = REPO / 'results/packet'
TABLE = json.loads((REPO / 'results/published_table.json').read_text())
BACKEND = {'Claude Code': 'claude', 'Codex CLI': 'codex', 'Perplexity': 'perplexity_api', 'scripted bot': 'expert',
           'CLI (Codex)': 'codex', 'CLI (Claude Code)': 'claude', 'API (Perplexity)': 'perplexity_api'}
NOTE = {'hold note': 'hold1', 'clock note': 'clock1', 'both notes': 'fullclock1'}
R2 = {(s['backend'], s['model'], s['think'], s['arm']): s for s in TABLE['setups'] if s['round'] == 'R2'}
BOT = TABLE['bots']['R2']
checked, diffs, missing = [], [], []


def decimals(x):
    s = repr(x)
    return len(s.split('.')[1]) if '.' in s and 'e' not in s else 0


def same(where, packet_value, exact):
    if packet_value is None and exact is None:
        return
    if isinstance(packet_value, float) or (isinstance(exact, float) and not isinstance(packet_value, bool)):
        ok = exact is not None and round(exact, decimals(packet_value)) == packet_value
    else:
        ok = packet_value == exact
    checked.append(where)
    if not ok:
        diffs.append(f'{where}: packet {packet_value!r}, recomputed {exact!r}')


def game1(s):
    return (s['by_game'].get('1') or {}).get('haul_over_ub', {}).get('mean')


def compare(where, row, s, keys):
    m = {'mean': s['haul_over_ub']['mean'], 'score': s['haul_over_ub']['mean'], 'se': s['haul_over_ub']['se'],
         '_se': s['haul_over_ub']['se'], 'maps': s['n_maps'], 'games': s['n_games'], 'arrived': s['n_arrived'],
         'game1': game1(s), 'score_game1': game1(s),
         'se_game1': (s['by_game'].get('1') or {}).get('haul_over_ub', {}).get('se')}
    for k in keys:
        if k in row:
            same(f'{where}.{k}', row[k], m[k])


prov = json.loads((PACKET / 'findings.provenance.json').read_text())
by_name = {}
for block in ('selected_rows', 'chart_rows'):
    for i, r in enumerate(prov[block]):
        s = BOT if r['path'] == 'scripted bot' else R2.get((BACKEND[r['path']], r['model'], r['think'], r['arm']))
        if s is None:
            diffs.append(f'findings.provenance.json {block}[{i}] {r["name"]}: no such setup in the table'); continue
        by_name[r['name']] = s
        if r.get('basis') == 'game 1' and r['path'] != 'scripted bot':
            continue      # one-game rows: the table's setup mean is the same game; compared through game1 below
        compare(f'findings.provenance.json {block}[{i}] {r["name"]}', r, s, ('mean', 'se', 'maps', 'games', 'arrived', 'game1'))
r = prov['bot']
by_name[r['name']] = BOT
compare('findings.provenance.json bot', r, BOT, ('mean', 'se', 'maps', 'games', 'arrived', 'game1'))

fnd = json.loads((PACKET / 'findings.json').read_text())
for i, r in enumerate(fnd['leaderboard']['rows']):
    s = by_name.get(r['name'])
    if s is None:
        diffs.append(f'findings.json leaderboard.rows[{i}] {r["name"]}: not matched'); continue
    compare(f'findings.json leaderboard.rows[{i}] {r["name"]}', r, s, ('score', '_se'))

fig = json.loads((PACKET / 'figures.json').read_text())
for block in ('rows', 'rows_other_settings', 'rows_with_notes'):
    for i, r in enumerate(fig['rank'][block]):
        think, note = r.get('setting') or r['sub'], r.get('note') or ''
        model = next((k[1] for k, v in R2.items() if v['display_name'].startswith(r['model'] + ' ·')), None)
        if model is None:
            model = next((m for m in {k[1] for k in R2} if r['model'].lower().replace(' ', '-') in m), None)
        s = R2.get((BACKEND.get(r.get('path'), ''), model, think, NOTE.get(note, 'standard')))
        if s is None:
            missing.append((f'figures.json rank.{block}[{i}] {r["name"]}', r, model, think, NOTE.get(note, 'standard')))
            continue
        keys = ('mean', 'se', 'maps', 'games', 'arrived')
        compare(f'figures.json rank.{block}[{i}] {r["name"]}', r, s, keys)

eff = json.loads((PACKET / 'effort_lines.json').read_text())
for i, m in enumerate(eff['round2']):
    model = next((k[1] for k, v in R2.items() if v['display_name'].startswith(m['model'] + ' ·')), None) or \
        next((x for x in {k[1] for k in R2} if m['model'].lower().replace(' ', '-') in x), None)
    for j, lv in enumerate(m['levels']):
        s = R2.get((BACKEND[m['path']], model, lv['level'], 'standard'))
        if s is None:
            diffs.append(f'effort_lines.json round2[{i}].levels[{j}]: not matched'); continue
        compare(f'effort_lines.json round2[{i}] {m["model"]} {lv["level"]}', lv, s, ('mean', 'se', 'maps', 'games', 'arrived'))

coh = json.loads((PACKET / 'release_cohort.json').read_text())
for i, r in enumerate(coh['round2']['rows']):
    model = next((k[1] for k, v in R2.items() if v['display_name'].startswith(r['model'] + ' ·')), None) or \
        next((x for x in {k[1] for k in R2} if r['model'].lower().replace(' ', '-') in x), None)
    path = {'Claude Code': 'claude', 'Codex CLI': 'codex', 'Perplexity': 'perplexity_api'}.get(r.get('served_through'), '')
    s = R2.get((path, model, r.get('effort'), 'standard'))
    if s is None:
        diffs.append(f'release_cohort.json round2.rows[{i}] {r["model"]}: not matched'); continue
    compare(f'release_cohort.json round2.rows[{i}] {r["model"]}', r, s, ('score', 'se', 'arrived', 'games', 'score_game1', 'se_game1'))

R1 = [s for s in TABLE['setups'] if s['round'] == 'R1']
PATHS = {'Claude Code': 'claude', 'Codex CLI': 'codex', 'Perplexity': 'perplexity_api', 'OpenAI API': 'openai_api',
         'Anthropic API': 'anthropic_api'}
chart = json.loads((PACKET / 'release_chart.json').read_text())
COHORT = {(r['model'], r['served_through']): r for r in coh['round1']['rows']}
outside = []


def round1_game1(where, r, s):
    g = s['by_game']['1']
    m = {'score': g['haul_over_ub']['mean'], 'se': g['haul_over_ub']['se'], 'maps': g['haul_over_ub']['n'],
         'games': g['n_games'], 'arrived': g['n_arrived']}
    for k in m:
        if k in r:
            same(f'{where}.{k}', r[k], m[k])


for block, rows in (('release_cohort.json round1.rows', coh['round1']['rows']), ('release_chart.json points', chart['points']),
                    ('release_chart.json annotations', chart['annotations'])):
    for i, r in enumerate(rows):
        where = f'{block}[{i}] {r["model"]}'
        if 'model_id' not in r:     # chart points name the model; the cohort row gives its id and folder
            r = dict(r, **{k: COHORT[r['model'], r['served_through']][k] for k in ('model_id', 'folder')})
        path = PATHS.get(r['served_through']) or ('openrouter_api' if r['served_through'].startswith('OpenRouter') else '')
        c = [s for s in R1 if s['backend'] == path and s['model'] == r['model_id'] and r['folder'] in s['sources']]
        if len(c) > 1:
            c = [s for s in c if s['arm'] == 'standard']
        if not c:
            outside.append((where, r)); continue
        round1_game1(where, r, c[0])
for where, ref in (('release_cohort.json round1.reference', coh['round1']['reference']),
                   ('release_chart.json reference', chart['reference'])):
    round1_game1(where, ref, TABLE['bots']['R1'])

n_table = len(checked)
print(f'{n_table} packet values compared with results/published_table.json; {len(diffs)} differ.')
if not ARGS.data:
    rest = [m[0] for m in missing] + [o[0] for o in outside]
    if rest:
        print(f'{len(rest)} packet rows have no setup in the table (games outside its folders; checked with --data):')
        for m in rest:
            print('  ' + m)
    for d in diffs:
        print('  ' + d)
    sys.exit(1 if diffs else 0)

# --- with --data: figures recomputed from the game logs -----------------------------------------------------------
logs = next((c for c in (ARGS.data / 'logs', ARGS.data) if (c / 'R2' / 'summary.jsonl').is_file()), None)
if logs is None:
    sys.exit(f'{ARGS.data}: no logs/R2/summary.jsonl here. Pass the dataset folder (the one that holds logs/).')
EXTRA = {'R2_pplx_fullclock1': ('R2', 1), 'R1api_parity': ('R1', 1)}    # folders outside the table, as game 1
spec = importlib.util.spec_from_file_location('dh_export_site_data', REPO / 'results/site_data/export_site_data.py')
exp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exp)
exp.FOLDERS = dict(exp.FOLDERS, **EXTRA)
with tempfile.TemporaryDirectory() as stub:
    stub = Path(stub)
    (stub / 'replays').mkdir()
    (stub / 'replays/index.json').write_text('[]\n')
    (stub / 'highlights.json').write_text('[]\n')
    exp.PILOT, exp.CODE, exp.SITE = logs, REPO / 'pilot', stub
    extra = [s for s in exp.build()['setups'] if set(s['sources']) <= set(EXTRA)]
X = {(s['round'], s['backend'], s['model'], s['think'], s['arm']): s for s in extra}
for where, r, model, think, arm in missing:
    s = X.get(('R2', BACKEND.get(r.get('path'), ''), model, think, arm))
    if s is None:
        diffs.append(f'{where}: no setup in the logs'); continue
    compare(where, r, s, ('mean', 'se', 'maps', 'games', 'arrived'))
    for k, v in (r.get('outcomes') or {}).items():
        same(f'{where}.outcomes.{k}', v, s['outcomes'].get(k, 0))
API = {'OpenAI API': 'openai_api', 'Anthropic API': 'anthropic_api'}
for where, r in outside:
    s = next((v for k, v in X.items() if k[0] == 'R1' and k[1] == API.get(r['served_through']) and k[2] == r['model_id']
              and k[3] == r['effort']), None)
    if s is None:
        diffs.append(f'{where}: no setup in the logs'); continue
    round1_game1(where, r, s)


def ms(v):
    return statistics.mean(v), statistics.stdev(v) / len(v) ** 0.5


def rows_of(path):
    return [json.loads(x) for x in open(path, encoding='utf-8') if x.strip()]


# effort_slopes.astra_low_versions: GPT-6.2 Astra (low), Codex CLI, Round 2
low = R2[('codex', 'gpt-6.2-astra', 'low', 'standard')]
seeds = (REPO / 'results/round2/seeds.txt').read_text().split()
ub = json.loads((REPO / 'results/round2/ub_market.json').read_text())
per = {}
for g in low['games']:
    per.setdefault(g['map'], {})[g['game']] = g['haul_over_ub']
rep = rows_of(logs / 'R2_effort_rep2_fix/summary.jsonl')[-1]
rmap = seeds.index(str(rep['seed'])) + 1
share = rep['haul'] / ub[str(rep['seed'])[:7]]
zero = [m for m in per if per[m][2] == 0 and m == rmap]
v = fig['effort_slopes']['astra_low_versions']
w = 'figures.json effort_slopes.astra_low_versions'
maps = sorted(per)
for name, g2 in (('as_scored', {m: per[m][2] for m in maps}),
                 ('without_the_unverifiable_zero', {m: per[m][2] for m in maps if m not in zero}),
                 ('with_the_replay', {m: share if m == rmap else per[m][2] for m in maps})):
    two = [(per[m][1] + g2[m]) / 2 if m in g2 else per[m][1] for m in maps]
    same(f'{w}.{name}.game2', v[name]['game2'], statistics.mean(g2.values()))
    if 'game2_maps' in v[name]:
        same(f'{w}.{name}.game2_maps', v[name]['game2_maps'], len(g2))
    for k, x in zip(('mean', 'se'), ms(two)):
        same(f'{w}.{name}.two_game.{k}', v[name]['two_game'][('mean', 'se').index(k)], x)
rv = v['with_the_replay']['replay']
for k, x in (('haul', rep['haul']), ('share', share), ('calls', rep['calls']), ('ticks', rep['ticks'])):
    same(f'{w}.with_the_replay.replay.{k}', rv[k], x)

# figures.json replay: the decision-replay exam (S2, final departure), from logs/replay_exam
CONDS = {'unchanged': 'C', 'ticks_given_back': 'I', 'notes_removed': 'N', 'notes_removed_ticks_given_back': 'NI'}


def counts(R, cond):
    X = [r for r in R if r['cond'] == cond]
    return None if not X else {'yes': sum(1 for r in X if r['outcome'] is True),
                               'scored': sum(1 for r in X if r['outcome'] is not None), 'asked': len(X)}


tot = {'yes': 0, 'scored': 0}
for i, r in enumerate(fig['replay']['rows']):
    R = [x for x in rows_of(logs / 'replay_exam' / Path(r['file']).name) if x['stratum'] == 'S2']
    where = f'figures.json replay.rows[{i}] {r["player"]}, {r["games"]}'
    same(f'{where}.states', r['states'], len({x['tag'] for x in R}))
    for k, c in CONDS.items():
        got = counts(R, c)
        for j in ('yes', 'scored', 'asked'):
            same(f'{where}.{k}.{j}', None if r[k] is None else r[k][j], None if got is None else got[j])
    for j in tot:
        tot[j] += counts(R, 'I')[j]
hd = fig['replay']['headline']
same('figures.json replay.headline.yes', hd['yes'], tot['yes'])
same('figures.json replay.headline.scored', hd['scored'], tot['scored'])
more = [x for f in ('R2_sol_s2ctl.jsonl', 'R2_astra6_s2ctl.jsonl') for x in rows_of(logs / 'replay_exam' / f)
        if x['stratum'] == 'S2']
five = [x for r in fig['replay']['rows'] for x in rows_of(logs / 'replay_exam' / Path(r['file']).name)
        if x['stratum'] == 'S2'] + more
given = [x for x in five if x['cond'] == 'I' and x['outcome'] is not None]
V1 = {'yes': sum(1 for x in given if x['outcome'] is True), 'scored': len(given),
      'less': sum(1 for x in given if x['before']['tick'] - x['shown']['tick'] < 1000)}   # fewer than 1,000 ticks given back

# money_time.json departure_v2: replay exam v2 (budget 3,000 against 4,000 ticks), from logs/replay_exam2
E2 = [x for f in sorted((logs / 'replay_exam2').glob('*.jsonl')) for x in rows_of(f)]
sets, shifts = {}, {}
for x in E2:
    sets.setdefault((x['model'], x['round']), {}).setdefault((x['source_folder'], x['tag'], x['call_index']), []).append(x)
for name, states in sets.items():
    for asks in states.values():
        plan = {c: [x['parsed']['planned_arrival_tick'] for x in asks if x['question'] == 'QO' and x['condition'] == c
                    and x['scored']] for c in 'CX'}
        if plan['C'] and plan['X']:
            shifts.setdefault(name, []).append(statistics.median(plan['X']) - statistics.median(plan['C']))


def answers(cond):
    A = [x for x in E2 if x['question'] == 'QB' and x['condition'] == cond and x['scored']]
    return sum(1 for x in A if x['parsed']['return_to_base_again'] is True), len(A)


by_set = [statistics.median(v) for v in shifts.values()]
V2 = {'yes_plus_1000_ticks': answers('X')[0], 'scored_plus_1000_ticks': answers('X')[1],
      'yes_unchanged': answers('C')[0], 'scored_unchanged': answers('C')[1],
      'planned_arrival_median_shift_ticks': statistics.median([d for v in shifts.values() for d in v]),
      'planned_arrival_shift_range_by_set': [min(by_set), max(by_set)],
      'states': sum(len(v) for v in sets.values()), 'sets': len(sets), 'models': len({m for m, _ in sets})}
money = json.loads((PACKET / 'money_time.json').read_text())
for k, x in V2.items():
    for j, part in enumerate(x if isinstance(x, list) else [x]):
        got = money['departure_v2'][k][j] if isinstance(x, list) else money['departure_v2'][k]
        same(f'money_time.json departure_v2.{k}' + (f'[{j}]' if isinstance(x, list) else ''), got, part)

# the replay texts: the counts they quote, in the order of the pattern's groups
WORDS = {'five': 5}
NO, YES, SC = V2['scored_plus_1000_ticks'] - V2['yes_plus_1000_ticks'], V2['yes_plus_1000_ticks'], V2['scored_plus_1000_ticks']
SHIFT, (LO, HI), ST = V2['planned_arrival_median_shift_ticks'], V2['planned_arrival_shift_range_by_set'], V2['states']


def quoted(where, text, pattern, exact):
    m = re.search(pattern, text)
    if m is None:
        diffs.append(f'{where}: the text no longer has the sentence this check reads ({pattern})'); return
    got = tuple(WORDS[g] if g in WORDS else int(g.replace(',', '').replace('−', '-')) for g in m.groups())
    same(where, got, tuple(exact))


landing = json.loads((PACKET / 'landing_decisions.json').read_text())['headline']
for where, text, pattern, exact in (
        ('figures.json replay.headline.text (v1)', hd['text'],
         r'less in (\d+) of (\d+) answers\) and left the map header unchanged: (\d+) yes of (\d+)\.',
         (V1['less'], V1['scored'], V1['yes'], V1['scored'])),
        ('figures.json replay.headline.text (v2)', hd['text'],
         r'(\d+) yes of (\d+), and the planned arrival moved by a median of (−?\d+) ticks \((−?\d+) to \+?(−?\d+) by set; '
         r'(\d+) states, (\w+) models\)', (YES, SC, SHIFT, LO, HI, ST, V2['models'])),
        ('landing_decisions.json headline.subline', landing['subline'],
         r'(\d+) of (\d+) answers, from (\d+) games', (NO, SC, ST)),
        ('landing_decisions.json headline.subline_note (v2)', landing['subline_note'],
         r'(\d+) of (\d+) scored answers said yes, and the planned arrival moved by a median of (−?\d+) ticks',
         (YES, SC, SHIFT)),
        ('landing_decisions.json headline.subline_note (v1)', landing['subline_note'],
         r'\((\d+) yes of (\d+)\) showed two clocks and gave less than 1,000 ticks in (\d+) answers',
         (V1['yes'], V1['scored'], V1['less'])),
        ('money_time.json note', money['note'],
         r'(\d+) of (\d+) answers still planned no further trip to base, and the planned arrival moved by a median of '
         r'(−?\d+) ticks \((\d+) games\)', (NO, SC, SHIFT, ST))):
    quoted(where, text, pattern, exact)

# highlights/highlights.json: every card against its games' summary rows and call logs
cache = {}


def calls(folder, tag):
    if (folder, tag) not in cache:
        cache[folder, tag] = {r['i']: r for r in rows_of(logs / folder / f'{tag}.calls.jsonl')}
    return cache[folder, tag]


def field(row, path):
    for k in str(path).split('.'):
        row = row[int(k)] if isinstance(row, list) else row[k]
    return row


sys.path.insert(0, str(REPO))
from deephaul.core import constants as C  # noqa: E402
RULE = {'halvine_kg': C.ORE_MASS[0], 'lift_divisor': C.UP_FUEL_KG, 'haul_ticks': C.DEFAULT.budgets[0][0]}
OPS = {'difference': lambda a, b: a - b, 'multiply': lambda a, b: a * b, 'floor_divide': lambda a, b: a // b}


def formula(f, players):
    """The value of a card's "why" formula: log values (player, call, field), rule constants and arithmetic."""
    if 'log' in f:
        p, call, path = f['log']
        return field(calls(players[p]['folder'], players[p]['tag'])[call], path)
    if 'rule' in f:
        return RULE[f['rule']]
    if 'count' in f:
        p, first, last, conds = f['count']
        L = calls(players[p]['folder'], players[p]['tag'])
        return sum(1 for n in range(first, last + 1) if all(field(L[n], k) == x for k, op, x in conds if op == 'eq'))
    return OPS[f['op']](*(formula(a, players) for a in f['args']))


cards = json.loads((REPO / 'results/highlights/highlights.json').read_text())['highlights']
for i, c in enumerate(cards):
    where = f'highlights.json highlights[{i}] {c["id"]}'
    for j, p in enumerate(c['players']):
        srow = [r for r in rows_of(logs / p['folder'] / 'summary.jsonl') if r.get('tag') == p['tag']][-1]
        for k, val in p['result'].items():
            got = max(r['pos'][1] for r in calls(p['folder'], p['tag']).values()) if k == 'max_y' else srow.get(k)
            same(f'{where}.players[{j}].result.{k}', val, got)
    for j, kf in enumerate(c.get('key_facts', [])):
        row = calls(kf['folder'], kf['tag'])[kf['first_call']]
        for k, val in kf['values'].items():
            got = row.get(k)
            if k == 'action' and isinstance(got, dict):
                got = {a: got.get(a) for a in val}
            same(f'{where}.key_facts[{j}].{k}', val, got)
    q = c.get('quote')
    if q:
        text = calls(q['folder'], q['tag'])[q['call']].get(q['field']) or ''
        same(f'{where}.quote.text', q['text'], text[q['offset']:q['offset'] + len(q['text'])])
    f = (c.get('why') or {}).get('formula')
    if f:
        try:
            got = formula(f, c['players'])
        except KeyError as e:
            diffs.append(f'{where}.why: formula not understood ({e})'); continue
        same(f'{where}.why.value', c['why']['value'], got)

print(f'{len(checked) - n_table} more values recomputed from the game logs in {logs}; {len(diffs)} differ in all.')
for d in diffs:
    print('  ' + d)
sys.exit(1 if diffs else 0)
