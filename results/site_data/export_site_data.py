#!/usr/bin/env python3
"""Generate the shared DeepHaul data file. Inputs stay read-only.

Seeds are decimal strings (they exceed JavaScript's safe integer range).
Top-level maps are R2; map_sets also provides the distinct R1 cohort.
Setup means and matrix cells average available repeats within each map first.
game_statistics and by_game retain the ordinary one-game readout statistics.
"""
import os
import argparse
import ast
import csv
import hashlib
import io
import json
import math
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

ROOT = Path(os.environ.get('DH_EXPORT_ROOT', '/work'))   # repo runs: DH_EXPORT_ROOT=<dir>
REPO = next(p for p in Path(__file__).resolve().parents if (p / "deephaul" / "__init__.py").is_file())
PILOT = Path(os.environ.get('DH_RUNS') or REPO / 'runs_build' / 'pilot')
CODE = REPO / 'pilot'
NOTES = Path(os.environ.get('DH_V1_NOTES') or REPO / 'experiments')   # the frozen v1 notes it reads (r2/), now in experiments/
SITE = Path(os.environ.get('DH_SITE', 'DH_SITE-is-not-set'))   # the old game site layout (engine/, replays/)

# Cohorts/game numbers: game_matrix.py:23-29; repeat precedence:
# two_game_table.py:16-24 and make_chart_data.py:89-111.
# Gemma's new-budget rerun is the published game-1 arm (make_chart_data.py:100),
# whereas game_matrix.py:26 labels it game 2. Preserve both as distinct arms.
FOLDERS = {
    'R1v03': ('R1', 1), 'R1v03_effort': ('R1', 1),
    'R1gen_cli': ('R1', 1), 'R1gen_cli_xhigh': ('R1', 1),
    'R1gen_api': ('R1', 1), 'R1api': ('R1', 1),
    'R1api_effort': ('R1', 1), 'R1or': ('R1', 1),
    'R1or_gemma2': ('R1', 1), 'R1exp_v03': ('R1', 1),
    'R1v03_rep2': ('R1', 2), 'R1cli_repeat': ('R1', 2),
    'R1v03_effort_rep2': ('R1', 2), 'R1gen_cli_rep2': ('R1', 2),
    'R1v03_cfull': ('R1', 1), 'R1v03_cfull_rep2': ('R1', 2),
    'R2': ('R2', 1), 'R2_effort': ('R2', 1), 'R2_gen': ('R2', 1),
    'R2_rep2': ('R2', 2), 'R2_effort_rep2': ('R2', 2),
    'R2_gen_rep2': ('R2', 2), 'R2_bot': ('R2', 1),
    **{'R2_' + h: ('R2', 1) for h in ('clock1', 'hold1', 'fullclock1')},
    **{'R2_' + h + '_rep2': ('R2', 2) for h in ('clock1', 'hold1', 'fullclock1')},   # 2026-12-03: hint arms' second games
    'R1pplx': ('R1', 1), 'R2_pplx': ('R2', 1), 'R2_pplx_rep2': ('R2', 2),   # 2026-12-03: Perplexity arms
    **{'R1adv_' + a: ('R1', 1) for a in ('A_sol62', 'A_terra61', 'A_sol56', 'S_sol62')},
}
PATH_NAMES = {'codex': 'Codex CLI', 'claude': 'Claude CLI',
              'openai_api': 'OpenAI API', 'anthropic_api': 'Anthropic API',
              'openrouter_api': 'OpenRouter API', 'perplexity_api': 'Perplexity API', 'expert': 'scripted bot'}

# Selective JSON projection: unrequested strings (including hidden reasoning,
# advice, notes, and prompts) are skipped lexically, never decoded or exported.
STRING = re.compile(r'"(?:[^"\\]|\\.)*"')
PUNCT = re.compile(r'["\[\]{}]')
DECODER = json.JSONDecoder()
USAGE = {k: True for k in ('input_tokens', 'cached_input_tokens',
         'cache_creation_input_tokens', 'cache_read_input_tokens',
         'output_tokens', 'reasoning_output_tokens')}
CALL_FIELDS = {'valid': True, 'raw': True, 'dt': True, 'meta': {
    'transport_error': True, 'stop_reason': True, 'finish_reason': True,
    'refusal': True, 'usd': True, 'usage': USAGE}}
ADVISOR_FIELDS = {'i': True, 'meta': {'usage': USAGE}}


def projected_json(s, fields):
    """Decode only the requested object fields, skipping other values."""
    def whitespace(i):
        while i < len(s) and s[i].isspace():
            i += 1
        return i

    def skip(i):
        if s[i] == '"':
            return STRING.match(s, i).end()
        if s[i] in '[{':
            depth, i = 1, i + 1
            while depth:
                m = PUNCT.search(s, i)
                if m is None:
                    raise ValueError('Unterminated JSON container')
                t, i = m.group(), m.end()
                if t == '"':
                    i = STRING.match(s, m.start()).end()
                else:
                    depth += 1 if t in '[{' else -1
            return i
        while i < len(s) and s[i] not in ',]} \r\n\t':
            i += 1
        return i

    def obj(i, wanted):
        i = whitespace(i)
        if s[i] != '{':
            return None, skip(i)
        out, i = {}, whitespace(i + 1)
        while s[i] != '}':
            key, i = DECODER.raw_decode(s, i)
            i = whitespace(i)
            if s[i] != ':':
                raise ValueError('Expected JSON colon')
            i = whitespace(i + 1)
            spec = wanted.get(key)
            if spec is True:
                out[key], i = DECODER.raw_decode(s, i)
            elif isinstance(spec, dict):
                out[key], i = obj(i, spec)
            else:
                i = skip(i)
            i = whitespace(i)
            if s[i] == ',':
                i = whitespace(i + 1)
            elif s[i] != '}':
                raise ValueError('Expected JSON comma')
        return out, i + 1
    return obj(0, fields)[0]


class Inputs:
    def __init__(self):
        self.files = {}

    def record(self, path, digest, size):
        entry = {'path': str(path), 'sha256': digest, 'bytes': size}
        if str(path) in self.files and self.files[str(path)] != entry:
            raise RuntimeError(f'Input changed during export: {path}; rerun')
        self.files[str(path)] = entry

    def read(self, path):
        data = path.read_bytes()
        self.record(path, hashlib.sha256(data).hexdigest(), len(data))
        return data.decode('utf-8')

    def lines(self, path, fields=None):
        h, size = hashlib.sha256(), 0
        with path.open('rb') as f:
            for line_no, raw in enumerate(f, 1):
                h.update(raw)
                size += len(raw)
                if raw.strip():
                    s = raw.decode('utf-8')
                    yield line_no, projected_json(s, fields) if fields else json.loads(s)
        self.record(path, h.hexdigest(), size)


def assignment(source, name):
    """Reuse literal constants without importing modules with readout side effects."""
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError(name)


def ms(values):
    # Faithful copy of arm_table.py:84-89. JSON null replaces undefined NaN.
    n = len(values)
    if not n:
        return {'mean': None, 'se': None, 'n': 0}
    m = sum(values) / n
    se = math.sqrt(sum((v - m) ** 2 for v in values) / (n - 1) / n) if n > 1 else None
    return {'mean': m, 'se': se, 'n': n}


def statistics(games):
    return {'n_games': len(games), 'n_arrived': sum(g['outcome'] == 'arrived' for g in games),
            'outcomes': dict(Counter(g['outcome'] for g in games)),
            'haul': ms([g['haul'] for g in games]),
            'haul_over_ub': ms([g['haul_over_ub'] for g in games])}


def call_metrics(inputs, path, model, prices):
    # Faithful streaming copy of arm_table.py:46-80; same summation order.
    z = dict(calls=0, invalid=0, lost=0, empty=0, refusals=0, budget=0,
             wall=0, usd=0.0, tin=0.0, tout=0.0, treas=0.0)
    for _, c in inputs.lines(path, CALL_FIELDS):
        z['calls'] += 1
        m = c.get('meta') or {}
        u = m.get('usage') or {}
        z['lost'] += bool(m.get('transport_error'))
        sr = m.get('stop_reason') or m.get('finish_reason')
        refused = bool(m.get('refusal')) or sr == 'refusal'
        invalid = not c.get('valid')
        z['invalid'] += invalid
        if invalid and refused:
            z['refusals'] += 1
        elif invalid and not str(c.get('raw') or '').strip() and sr in ('max_tokens', 'length'):
            z['budget'] += 1
        elif invalid and (not str(c.get('raw') or '').strip() or str(c.get('raw')).startswith('API Error')):
            z['empty'] += 1
        if m.get('usd') is not None:
            z['usd'] += m['usd']
        elif model in prices and u:
            pu, pw, pr, po = prices[model]
            if 'cached_input_tokens' in u:
                i, cr = u.get('input_tokens') or 0, u.get('cached_input_tokens') or 0
                z['usd'] += ((i - cr) * pu + cr * pr) / 1e6
            else:
                z['usd'] += ((u.get('input_tokens') or 0) * pu + (u.get('cache_creation_input_tokens') or 0) * pw
                             + (u.get('cache_read_input_tokens') or 0) * pr) / 1e6
            z['usd'] += (u.get('output_tokens') or 0) * po / 1e6
        z['tin'] += (u.get('input_tokens') or 0) + (u.get('cache_creation_input_tokens') or 0) + (u.get('cache_read_input_tokens') or 0)
        z['tout'] += u.get('output_tokens') or 0
        z['treas'] += u.get('reasoning_output_tokens') or 0  # count only, never reasoning text
        z['wall'] += c.get('dt') or 0
    return z


def arm_name(sub, r):
    if sub.startswith('R1adv_'):
        return 'advisor:' + sub.removeprefix('R1adv_')
    if r['model'] == 'google/gemma-4-31b-it':
        return 'gemma_new_budget' if sub == 'R1or_gemma2' else 'gemma_original_budget'
    return r.get('hint') or 'standard'


def display_model(model):
    if model.startswith('gpt-'):
        return 'GPT-' + model[4:].replace('-', ' ').title()
    return {'claude-opus-5-5': 'Claude Opus 5.5', 'claude-fable-5-2': 'Claude Fable 5.2',
            'claude-haiku-5-5': 'Claude Haiku 5.5', 'claude-sonnet-5-5': 'Claude Sonnet 5.5'}.get(model, model)


def build():
    inputs = Inputs()
    arm_code = inputs.read(CODE / 'arm_table.py')
    ub = assignment(arm_code, 'UB')  # arm_table.py:23-27: R1 keys keep priority
    for prefix, value in json.loads(inputs.read(CODE / 'ub_r2.json')).items():
        ub.setdefault(prefix, value)
    r2ub = json.loads(inputs.read(NOTES / 'r2/ub_market.json'))
    assert all(ub[k] == v for k, v in r2ub.items()), 'R2 UB sources disagree'
    prices = assignment(arm_code, 'PRICE')
    seeds = {'R1': assignment(inputs.read(CODE / 'v1_table.py'), 'SEEDS'),
             'R2': [int(x) for x in inputs.read(PILOT / 'R2/seeds.txt').split()]}
    assert all(len(v) == len(set(v)) == 16 for v in seeds.values())
    assert not set(seeds['R1']) & set(seeds['R2'])
    assert len({str(s)[:7] for ss in seeds.values() for s in ss}) == 32
    for name in ('readout_nov30.py', 'make_chart_data.py', 'two_game_table.py', 'jrep_table.py', 'game_matrix.py'):
        inputs.read(CODE / name)
    inputs.read(NOTES / 'r2/R2_NOTES.md')
    inputs.read(Path(__file__).resolve())
    maps = {rnd: [{'map': i + 1, 'seed': str(s), 'ub_market': ub[str(s)[:7]]}
                  for i, s in enumerate(ss)] for rnd, ss in seeds.items()}
    excluded, source_rows, total = [], {}, 0

    def exclude(sub, line, r, reason):
        excluded.append(dict(source=sub, line=line, tag=r.get('tag'), seed=str(r.get('seed')), reason=reason))

    # Faithful selection from readout_nov30.py:17-40 / arm_table.py:33-43.
    # exploratory is intentionally not filtered. Quota outcomes use the broader
    # Nov30 'quota' prefix; on these inputs it agrees with arm_table's quota_stop.
    for f in sorted(PILOT.glob('*/summary.jsonl')):
        sub, last = f.parent.name, {}
        for line, r in inputs.lines(f):
            total += 1
            if r.get('rules_version') != 'dh-0.3':
                reason = 'rules_version'
            elif r.get('variant') != 'fog':
                reason = 'variant'
            elif sub not in FOLDERS:
                reason = 'outside_registered_cohorts'
            elif r['seed'] not in seeds[FOLDERS[sub][0]]:
                reason = 'seed_outside_round'
            elif str(r['outcome']).startswith('quota'):
                reason = 'quota_stop'
            else:
                reason = None
            if reason:
                exclude(sub, line, r, reason)
                continue
            if r.get('quota_stop'):
                raise ValueError('Non-quota outcome with quota_stop flag: readout definitions disagree')
            key = (r['backend'], r['model'], r.get('think'), r.get('hint') or None, r['seed'])
            if key in last:
                oldline, old = last[key]
                exclude(sub, oldline, old, 'superseded_in_folder')
            last[key] = (line, r)
        source_rows[sub] = last

    selected, setup_info = {}, {}
    # Explicit source precedence; never infer repeat number from matching scores.
    for sub, (rnd, gnum) in FOLDERS.items():
        for line, r in source_rows.get(sub, {}).values():
            arm = arm_name(sub, r)
            key = (rnd, r['backend'], r['model'], r.get('think'), r.get('hint') or None, r['variant'], arm)
            info = setup_info.setdefault(key, {'expected_games': set(), 'sources': set()})
            info['expected_games'].add(gnum)
            info['sources'].add(sub)
            cell = (key, gnum, r['seed'])
            if cell in selected:
                exclude(sub, line, r, 'repeat_source_precedence')
                continue
            selected[cell] = (sub, line, r)

    groups, accepted = defaultdict(list), 0
    for (key, gnum, seed), (sub, line, r) in selected.items():
        if r['backend'] == 'expert':
            metrics = {'calls': r['calls'], 'invalid': r.get('invalid', 0)}
        else:
            metrics = call_metrics(inputs, PILOT / sub / (r['tag'] + '.calls.jsonl'), r['model'], prices)
            if r['outcome'] == 'invalid_streak' and metrics['empty'] >= 5:
                exclude(sub, line, r, 'backend_failure')
                continue
        rnd = key[0]
        g = dict(seed=str(seed), map=seeds[rnd].index(seed) + 1, game=gnum,
                 source=sub, source_line=line, tag=r['tag'], outcome=r['outcome'],
                 haul=r['haul'], ub_market=ub[str(seed)[:7]],
                 haul_over_ub=r['haul'] / ub[str(seed)[:7]], ticks=r['ticks'],
                 exploratory=r.get('exploratory'), **metrics)
        g['clock'] = (3000 - r['ticks']) / 3000 if r['outcome'] == 'arrived' else None
        if sub.startswith('R1adv_'):
            # Numeric fields only, reproducing readout_nov30.py:141-159.
            af = PILOT / sub / (r['tag'] + '.advisor.jsonl')
            events = []
            if af.exists():
                for _, e in inputs.lines(af, ADVISOR_FIELDS):
                    u = (e.get('meta') or {}).get('usage') or {}
                    events.append({'i': e['i'], 'input_tokens': u.get('input_tokens') or 0,
                                   'output_tokens': u.get('output_tokens') or 0})
            g['advisor'] = {'asks': r.get('advisor_asks', 0), 'events': events}
        if sub == 'R2_effort_rep2' and r['model'] == 'gpt-6.2-astra' and r.get('think') in ('low', 'xhigh'):   # medium (Dec 3) was unthrottled
            g['note'] = 'Descriptive only: played under Astra throttle (game_matrix.py:95-97).'
        groups[key].append(g)
        accepted += 1

    setups, bots, matrix_rows = [], {}, []
    for key, info in setup_info.items():
        rnd, backend, model, think, hint, variant, arm = key
        games = groups[key]
        sid = '|'.join(str(x) if x is not None else '-' for x in key)
        by_map = defaultdict(list)
        for g in games:
            by_map[g['seed']].append(g)
        # readout_nov30.py:43-49,68-71: average AVAILABLE repeats per map,
        # equal map weight. Both-paired-only results remain reconstructible.
        cells = [mean(g['haul_over_ub'] for g in by_map[str(s)]) if by_map[str(s)] else None for s in seeds[rnd]]
        name = f'{display_model(model)} · {think or "default"} · {PATH_NAMES.get(backend, backend)}'
        if arm != 'standard':
            name += ' · ' + arm
        by_game = {}
        for num in sorted(info['expected_games']):
            gs = [g for g in games if g['game'] == num]
            by_game[str(num)] = {**statistics(gs), 'expected_maps': 16,
                                'missing_maps': [i + 1 for i, s in enumerate(seeds[rnd]) if str(s) not in {g['seed'] for g in gs}]}
        incomplete = [f'g{k}: n = {v["n_games"]} of 16' for k, v in by_game.items() if v['n_games'] < 16]
        stats = statistics(games)
        setup = dict(id=sid, round=rnd, backend=backend, model=model, think=think,
                     hint=hint, variant=variant, arm=arm, display_name=name,
                     figure_label=name + (' (' + '; '.join(incomplete) + ')' if incomplete else ''),
                     sources=sorted(info['sources']), n_maps=len([v for v in cells if v is not None]),
                     n_games=stats['n_games'], n_arrived=stats['n_arrived'], outcomes=stats['outcomes'],
                     haul=ms([mean(g['haul'] for g in by_map[str(s)]) for s in seeds[rnd] if by_map[str(s)]]),
                     haul_over_ub=ms([x for x in cells if x is not None]),
                     game_statistics=stats, by_game=by_game, incomplete=bool(incomplete), games=games)
        if backend == 'expert':
            bots[rnd] = setup
        else:
            setups.append(setup)
            matrix_rows.append({'setup_id': sid, 'round': rnd, 'values': cells,
                                'n_games': [len(by_map[str(s)]) for s in seeds[rnd]],
                                'by_game': {str(num): [next((g['haul_over_ub'] for g in by_map[str(s)] if g['game'] == num), None)
                                                      for s in seeds[rnd]] for num in sorted(info['expected_games'])}})

    # The separately supplied CSV is an independent bot cross-check, not extra games.
    csv_rows = list(csv.DictReader(io.StringIO(inputs.read(NOTES / 'r2/bot_results.csv'))))
    b = {g['seed']: g for g in bots['R2']['games']}
    assert len(csv_rows) == len(b) == 16
    for r in csv_rows:
        g = b[r['seed']]
        for field in ('haul', 'ticks', 'calls', 'ub_market'):
            assert int(r[field]) == g[field], ('Bot sources disagree', r['seed'], field)
        assert r['outcome'] == g['outcome']
        assert float(r['haul_over_ub']) == g['haul_over_ub']

    # Keep the site's existing replay API metadata intact; no replay body is read.
    replay_maps = json.loads(inputs.read(SITE / 'replays/index.json'))
    highlights = json.loads(inputs.read(SITE / 'highlights.json'))
    player_models = {'codex': 'gpt-6.2-astra', 'opus': 'claude-opus-5-5',
                     'fable': 'claude-fable-5-2', 'bot': bots['R1']['model']}
    for m in replay_maps:
        for player, result in m['results'].items():
            candidates = [g for s in setups + [bots['R1']] if s['round'] == 'R1' and s['model'] == player_models.get(player)
                          and s['arm'] == 'standard' and s['think'] in ('high', None)
                          for g in s['games'] if g['seed'] == m['seed'] and g['game'] == 1]
            matching = [g for g in candidates if (g['haul'], g['outcome']) == (result['haul'], result['outcome'])]
            if len(matching) == 1:
                matching[0]['replay'] = {'file': m['file'], 'player': player, 'seed': m['seed'],
                                         'asset': 'replays/' + Path(m['file']).with_suffix('.dhz').name}

    assert total == accepted + len(excluded), (total, accepted, len(excluded))
    return dict(schema_version=1, maps=maps['R2'], map_sets=maps, setups=setups,
                matrix={'metric': 'haul_over_ub', 'aggregation': 'mean of available games within each map',
                        'map_numbers': list(range(1, 17)), 'rows': matrix_rows},
                bot=bots['R2'], bots=bots,
                replays={'maps': replay_maps, 'highlights': highlights},
                meta={'generated_at': datetime.now(timezone.utc).isoformat(),
                      'inputs': sorted(inputs.files.values(), key=lambda x: x['path']),
                      'rows_read': total, 'rows_included': accepted,
                      'rows_excluded': len(excluded), 'exclusions_by_reason': dict(Counter(x['reason'] for x in excluded)),
                      'excluded_rows': excluded,
                      'definitions': {
                          'seeds': 'Decimal strings; map numbers are cohort-specific, starting at 1.',
                          'selection': 'dh-0.3, fog, cohort, non-quota; last row per folder/setup/seed then backend-failure exclusion.',
                          'exploratory': 'Retained, as in the readout code.',
                          'backend_failure': 'invalid_streak with >=5 empty/API Error invalid replies; refusal and budget stops do not qualify.',
                          'normalization': 'Each raw haul / UB_market for its seven-digit seed prefix, without rounding or clamping.',
                          'statistics': 'Setup means/SE use available repeat means per map; game_statistics pools games; by_game uses one value per map.',
                          'se': 'sqrt(sum((x-mean)^2)/(n-1)/n); null if n<2. Null mean if n=0.',
                          'matrix': 'Rows reference setup_id and round; values follow map_sets[round]. Missing values are null, played zeroes are 0.',
                          'readout_variants': 'Nov30 ladder omits R1cli_repeat; make_chart_data includes those four fallback second games. Gemma rerun is a separate budget arm.',
                          'privacy': 'Only visible raw reply for empty/error classification and numeric call/advisor metadata decoded. Hidden text skipped.',
                      }})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / 'out/site_data.json')
    args = parser.parse_args()
    dest = args.out.resolve()
    if not dest.is_relative_to(ROOT):
        parser.error('Output must be under /work')
    data = build()
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    tmp.replace(dest)
    print(f'Wrote {dest}: {len(data["setups"])} setups; {data["meta"]["rows_included"]} games; '
          f'{data["meta"]["rows_excluded"]} excluded rows.')


if __name__ == '__main__':
    main()
