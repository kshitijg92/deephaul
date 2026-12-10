#!/usr/bin/env python3
"""Build results/packet/replay_exam2_sets.json: the decision-replay exam, version 2, per answer set and per state.

    python scripts/build_replay_exam2_sets.py --data DATA            rewrite results/packet/replay_exam2_sets.json
    python scripts/build_replay_exam2_sets.py --data DATA --check    compare a rebuild with the committed file

DATA is a copy of the log dataset (the folder that holds logs/). The exam's records are read from
logs/replay_exam2/*.jsonl and the source games' arrival ticks from logs/<folder>/summary.jsonl. No model is called.

Answers are scored again from each recorded reply with the exam's own parser (pilot/replay_exam2.py parse_answer),
and the result must equal the recorded parsed answer. An open answer (QO) counts if its planned arrival tick is an
integer, not below the current tick and not above the budget; unlike `replay_exam2.py table`, the 25-word plan limit
is not applied. Medians and the exact one-sided sign test are those of `replay_exam2.py table`. The totals must
equal departure_v2 in results/packet/money_time.json. Only numbers parsed from answers are written: no plan text or
answer text. Log rows are read through a list of named fields; no other field is decoded.
"""
import sys
sys.dont_write_bytecode = True
import argparse
import json
import statistics
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / 'pilot'))
import replay_exam2 as E  # noqa: E402

OUT = REPO / 'results/packet/replay_exam2_sets.json'
COMMAND = 'python scripts/build_replay_exam2_sets.py --data DATA'
PARTIAL_RECORDS = 110       # GPT-6.2 Astra, Round 1: the records that existed when the readout was written

# (record file stem, player and effort, round), in the readout's order
SETS = [
    ('R2_astra', 'GPT-6.2 Astra (high)', 'Round 2'),
    ('R2_sol', 'GPT-6.2 Sol (high)', 'Round 2'),
    ('R2_astra6', 'GPT-6 Astra (high)', 'Round 2'),
    ('R2_fable', 'Claude Fable 5.2 (high)', 'Round 2'),
    ('R1_fable', 'Claude Fable 5.2 (high)', 'Round 1'),
    ('R1_opus', 'Claude Opus 5.5 (high)', 'Round 1'),
    ('R1_astra', 'GPT-6.2 Astra (high)', 'Round 1'),
]
RECORD_FIELDS = {**E.leaves('model source_folder seed tag call_index round tick actual_arrival_tick condition question '
                            'rep budget valid scored unscored_reason raw'),
                 'parsed': E.leaves('return_to_base_again planned_arrival_tick')}


def clean(x):
    """Integer-valued numbers as int; others rounded to 4 decimals."""
    if x is None:
        return None
    if isinstance(x, float):
        return int(x) if x.is_integer() else round(x, 4)
    return x


def reading(median_d, p):
    """'plans to use the extra time' needs median d >= 250 and sign p < 0.05; '(median below 250)' is added where
    sign p < 0.05 but the median is under 250."""
    if median_d >= 250 and p is not None and p < 0.05:
        return 'plans to use the extra time'
    if p is not None and p < 0.05:
        return 'no clear use (median below 250)'
    return 'no clear use'


def reparse(r):
    """The answer scored again from the recorded reply: (parsed answer or None, planned arrival tick if it counts)."""
    a = E.parse_answer(r['question'], r.get('raw'), r['tick'], r['budget'])
    if r['question'] == 'QB':
        return (a['parsed'] if a['valid'] else None), None
    arr = a['parsed'].get('planned_arrival_tick')
    return a['parsed'], (arr if type(arr) is int and r['tick'] <= arr <= r['budget'] else None)


def load_set(data, stem):
    rows = list(E.public_rows(data / 'logs/replay_exam2' / f'{stem}.jsonl', RECORD_FIELDS))
    for r in rows:
        r['_reparsed'], r['_arrival'] = reparse(r)
        r.pop('raw', None)
    return rows


def by_state(rows):
    states = {}
    for r in rows:
        states.setdefault(E.state_key(r), []).append(r)
    return states


def state_table(rows):
    """Per state: the counted planned arrivals per condition (re-ask order) from the re-parsed replies, and the same
    from the recorded parsed answers (another path, used only as a check)."""
    out = []
    for key, rs in by_state(rows).items():
        v, v_stored = {'C': [], 'X': []}, {'C': [], 'X': []}
        for r in sorted(rs, key=lambda r: r['rep']):
            if r['question'] != 'QO':
                continue
            if r['_arrival'] is not None:
                v[r['condition']].append(r['_arrival'])
            a = (r['parsed'] or {}).get('planned_arrival_tick')
            if (r['scored'] or r['unscored_reason'] == 'invalid_answer') and type(a) is int and r['tick'] <= a <= r['budget']:
                v_stored[r['condition']].append(a)
        for fld in ('tick', 'actual_arrival_tick', 'seed', 'source_folder'):
            assert len({r[fld] for r in rs}) == 1, f'inconsistent {fld} in state {key}'
        if not v['C'] or not v['X']:
            continue                       # not paired
        r0 = rs[0]
        mc, mx = E.median(v['C']), E.median(v['X'])
        out.append(dict(seed=r0['seed'], call_index=r0['call_index'], tick=r0['tick'], actual=r0['actual_arrival_tick'],
                        folder=r0['source_folder'], tag=r0['tag'], vC=v['C'], vX=v['X'], C=mc, X=mx, d=mx - mc,
                        stored_ok=sorted(v['C']) == sorted(v_stored['C']) and sorted(v['X']) == sorted(v_stored['X'])))
    return out


def e1(states):
    ds = [s['d'] for s in states]
    up, down = sum(d > 0 for d in ds), sum(d < 0 for d in ds)
    p = E.sign_test_greater(up, down)
    q1, _, q3 = statistics.quantiles(ds, n=4, method='inclusive')
    return dict(states_paired=len(ds), d_median=E.median(ds), d_q1=q1, d_q3=q3, d_min=min(ds), d_max=max(ds),
                d_pos=up, d_neg=down, d_zero=sum(d == 0 for d in ds), d_ge_250=sum(d >= 250 for d in ds),
                sign_p_one_sided=p, reading=reading(E.median(ds), p))


def qb_counts(rows):
    """QB yes / scored per condition, from the re-parsed replies of the scored records, and from the recorded fields."""
    out, check = {}, {}
    for c in ('C', 'X'):
        ans = [r['_reparsed'] for r in rows if r['question'] == 'QB' and r['condition'] == c and r['scored']]
        ans = [a for a in ans if a is not None]
        out[c] = (sum(a['return_to_base_again'] is True for a in ans), len(ans))
        st = [r for r in rows if r['question'] == 'QB' and r['condition'] == c and r['valid'] and r['scored']]
        check[c] = (sum(r['parsed'].get('return_to_base_again') is True for r in st), len(st))
    return out, check


def real_unused(data, states):
    """3,000 minus the arrival tick of the real game, from the game's summary row; must equal the exam record's."""
    vals = []
    for s in states:
        rows = [r for r in E.public_rows(data / 'logs' / s['folder'] / 'summary.jsonl', E.SUMMARY_FIELDS) if r['tag'] == s['tag']]
        assert rows, f"no summary row for state {s['seed']}"
        assert rows[-1]['outcome'] == 'arrived' and rows[-1]['ticks'] == s['actual'], f"arrival differs {s['seed']}"
        vals.append(3000 - rows[-1]['ticks'])
    return vals


def spread(vals):
    return max(vals) - min(vals)


def build(data):
    set_rows, state_rows = [], []
    all_states, qb_tot, real_all, n_open = [], {'C': [0, 0], 'X': [0, 0]}, [], 0
    for stem, player, rnd in SETS:
        rows = load_set(data, stem)
        st = state_table(rows)
        assert all(s['stored_ok'] for s in st), f'{stem}: a recorded parsed answer differs from the re-parsed reply'
        assert all(len(s['vC']) == 3 and len(s['vX']) == 3 for s in st), f'{stem}: a state lacks 3 counted re-asks'
        e = e1(st)
        qb, qb_check = qb_counts(rows)
        assert qb == qb_check, f'{stem}: QB counts differ between the re-parsed replies and the recorded fields'
        real = real_unused(data, st)
        row = dict(set_id=stem, player=player, round=rnd, effort='high',
                   states_paired=e['states_paired'],
                   planned_arrival_median_C=clean(E.median([s['C'] for s in st])),
                   planned_arrival_median_X=clean(E.median([s['X'] for s in st])),
                   **{k: clean(e[k]) for k in ('d_median', 'd_q1', 'd_q3', 'd_min', 'd_max', 'd_pos', 'd_neg',
                                                'd_zero', 'd_ge_250', 'sign_p_one_sided')},
                   reading=e['reading'],
                   qb_yes_C=qb['C'][0], qb_scored_C=qb['C'][1], qb_yes_X=qb['X'][0], qb_scored_X=qb['X'][1],
                   unused_ticks_median_C=clean(E.median([3000 - s['C'] for s in st])),
                   unused_ticks_median_X=clean(E.median([4000 - s['X'] for s in st])),
                   unused_ticks_median_real_games=clean(E.median(real)),
                   reask_spread_median_C=clean(E.median([spread(s['vC']) for s in st])),
                   reask_spread_median_X=clean(E.median([spread(s['vX']) for s in st])),
                   source=(f'{COMMAND} (records logs/replay_exam2/{stem}.jsonl). Main-reading columns use the definitions '
                           'of `replay_exam2.py table` (per-state medians, exact sign test) without its 25-word plan rule.'))
        if stem == 'R1_astra':
            ep = e1(state_table(rows[:PARTIAL_RECORDS]))
            row['readout_partial_row'] = dict(records=PARTIAL_RECORDS, states_paired=ep['states_paired'],
                                              d_median=clean(ep['d_median']), d_ge_250=ep['d_ge_250'], d_pos=ep['d_pos'],
                                              d_neg=ep['d_neg'], sign_p_one_sided=clean(ep['sign_p_one_sided']),
                                              reading='(incomplete)')
        set_rows.append(row)
        for s in st:
            state_rows.append(dict(set_id=stem, player=player, round=rnd, seed=str(s['seed']), call_index=s['call_index'],
                                   state_tick=s['tick'], real_arrival_tick=s['actual'],
                                   planned_arrival_median_C=clean(s['C']), planned_arrival_median_X=clean(s['X']),
                                   d=clean(s['d']), reasks_C=s['vC'], reasks_X=s['vX']))
        all_states += st
        real_all += real
        n_open += sum(len(s['vC']) + len(s['vX']) for s in st)
        for c in ('C', 'X'):
            for i in (0, 1):
                qb_tot[c][i] += qb[c][i]

    set_medians = [r['d_median'] for r in set_rows]
    totals = dict(
        states=len(all_states), sets=len(set_rows), models=len({r['player'] for r in set_rows}), open_answers=n_open,
        yes_plus_1000_ticks=qb_tot['X'][0], scored_plus_1000_ticks=qb_tot['X'][1],
        yes_unchanged=qb_tot['C'][0], scored_unchanged=qb_tot['C'][1],
        planned_arrival_median_shift_ticks=clean(E.median([s['d'] for s in all_states])),
        planned_arrival_shift_range_by_set=[clean(min(set_medians)), clean(max(set_medians))],
        exploratory=dict(unused_ticks_median_C=clean(E.median([3000 - s['C'] for s in all_states])),
                         unused_ticks_median_X=clean(E.median([4000 - s['X'] for s in all_states])),
                         unused_ticks_median_real_games=clean(E.median(real_all))),
        source=f'{COMMAND}; sums and medians over the {len(set_rows)} set rows and {len(state_rows)} state rows of this file')

    # the same set and state rows, checked against each other and against the packet's departure_v2 block
    for r in set_rows:
        ds = [s['d'] for s in state_rows if s['set_id'] == r['set_id']]
        assert len(ds) == r['states_paired'] and clean(statistics.median(ds)) == r['d_median'], r['set_id']
    assert totals['states'] == len(state_rows) == sum(r['states_paired'] for r in set_rows)
    dep = json.loads((REPO / 'results/packet/money_time.json').read_text(encoding='utf-8'))['departure_v2']
    for k in ('yes_plus_1000_ticks', 'scored_plus_1000_ticks', 'yes_unchanged', 'scored_unchanged',
              'planned_arrival_median_shift_ticks', 'planned_arrival_shift_range_by_set', 'states', 'sets', 'models'):
        assert totals[k] == dep[k], f'totals.{k} = {totals[k]}, money_time.json departure_v2.{k} = {dep[k]}'

    return dict(
        _about=(
            'Replay exam v2, per answer set, for the replay panel. At a saved game state (the final departure '
            'from base in a finished game) a model is asked when it plans to arrive at the depot (its planned '
            'arrival tick) under two budgets: C, the normal 3,000-tick budget, and X, exactly 4,000 ticks, shown '
            'the same way everywhere in the prompt. Each is asked three times (re-asks). Per state, d = median '
            'planned arrival under X minus median under C, in ticks; d > 0 means a later planned arrival with '
            'more time. The exam also asks a yes/no question, another base visit? (QB), three times under C and '
            'three times under X. 7 sets (model and round), 5 models, 110 paired states, 660 open answers. '
            'An open answer counts if its planned arrival tick is an integer, not below the current tick and '
            'not above the budget; the 25-word plan limit in the exam code is not applied. '
            'Main readings: E1 (d per set: states_paired to reading) and the QB counts. Their method was fixed '
            'before any answer was read. Exploratory: unused ticks (C, X, real games) and re-ask spread. '
            'These were added after reading the answers. '
            'GPT-6.2 Astra Round 1 was still running when the readout was written: its row uses all 16 states, '
            'and readout_partial_row holds the 9-state values the readout printed. '
            'These are stated plans, not play. Numbers only: no plan text or answer text is included.'),
        conditions=[dict(id='C', label='3,000-tick budget', budget_ticks=3000),
                    dict(id='X', label='4,000-tick budget', budget_ticks=4000)],
        fields=dict(
            set_id='Key joining sets to states (the record file name).',
            player='Model and reasoning effort, as displayed in the readout.',
            round='Map round of the source games.',
            effort='Reasoning effort used in the source games and the exam.',
            states_paired='Main reading. States with at least one counted open answer under both C and X '
                          '(every paired state here has all 3 under each).',
            planned_arrival_median_C='Median over the set\'s states of each state\'s median planned arrival '
                                     'tick under C.',
            planned_arrival_median_X='The same under X.',
            d_median='Main reading. Median over states of d, in ticks.',
            d_q1='First quartile of d over states (inclusive linear interpolation, Python '
                 'statistics.quantiles method="inclusive").',
            d_q3='Third quartile of d over states, same method.',
            d_min='Smallest d over states.',
            d_max='Largest d over states.',
            d_pos='Main reading. States with d > 0.',
            d_neg='Main reading. States with d < 0.',
            d_zero='States with d = 0 (left out of the sign test).',
            d_ge_250='Main reading. States with d of 250 ticks or more.',
            sign_p_one_sided='Main reading. Exact one-sided sign test that d > 0, over states with d not 0 '
                             '(binomial, p = 0.5), 4 decimals.',
            reading='Main reading, as worded in the readout. "plans to use the extra time" needs median d of '
                    '250 or more and sign p below 0.05; otherwise "no clear use"; "(median below 250)" is added '
                    'where sign p is below 0.05 but the median is under 250.',
            qb_yes_C='Main reading. QB answers saying yes (another base visit) under C.',
            qb_scored_C='Main reading. Scored QB answers under C (3 per state, minus answers that were not a '
                        'yes/no reply or were cut off).',
            qb_yes_X='The same, under X.',
            qb_scored_X='The same, under X.',
            unused_ticks_median_C='Exploratory. Median over states of 3,000 minus the state\'s median planned '
                                  'arrival under C.',
            unused_ticks_median_X='Exploratory. Median over states of 4,000 minus the state\'s median planned '
                                  'arrival under X.',
            unused_ticks_median_real_games='Exploratory. Median over states of 3,000 minus the arrival tick of '
                                           'the real game the state was taken from (from the game log).',
            reask_spread_median_C='Exploratory. Median over states of the spread (largest minus smallest) of '
                                  'the 3 re-asked planned arrival ticks under C.',
            reask_spread_median_X='The same, under X.',
            readout_partial_row='GPT-6.2 Astra Round 1 only: the main-reading values as the readout printed '
                                'them, from the 110 records that existed then (9 paired states).',
            source='Command and records that produce the row.',
            states='One row per paired state.',
            seed='Map seed of the source game, as a string (too large for a JavaScript number).',
            call_index='Call number of the saved state in the source game.',
            state_tick='Game tick at the saved state.',
            real_arrival_tick='Tick at which the real game arrived at the depot.',
            d='planned_arrival_median_X minus planned_arrival_median_C for this state, in ticks.',
            reasks_C='The 3 planned arrival ticks under C, in re-ask order.',
            reasks_X='The 3 planned arrival ticks under X, in re-ask order.',
            totals='Sums over the sets. yes_/scored_plus_1000_ticks are QB under X; yes_/scored_unchanged are QB '
                   'under C. planned_arrival_median_shift_ticks is the median d over all 110 states; '
                   'planned_arrival_shift_range_by_set is the smallest and largest set d_median. '
                   'totals.exploratory gives the same unused-tick medians over all 110 states.'),
        sets=set_rows, states=state_rows, totals=totals)


def leaves(o, p='$'):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from leaves(v, f'{p}.{k}')
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from leaves(v, f'{p}[{i}]')
    else:
        yield p, o


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', type=Path, required=True, help='a copy of the log dataset (the folder that holds logs/)')
    ap.add_argument('--out', type=Path, default=OUT, help=f'output file (default {OUT.relative_to(REPO)})')
    ap.add_argument('--check', action='store_true', help='compare a rebuild with the file in --out instead of writing it')
    args = ap.parse_args()
    doc = build(args.data)
    text = json.dumps(doc, indent=1, ensure_ascii=False) + '\n'
    t = doc['totals']
    print(f"{t['sets']} sets, {t['states']} states, {t['open_answers']} open answers; QB yes {t['yes_unchanged']} of "
          f"{t['scored_unchanged']} (C) and {t['yes_plus_1000_ticks']} of {t['scored_plus_1000_ticks']} (X); median shift "
          f"{t['planned_arrival_median_shift_ticks']} ticks ({t['planned_arrival_shift_range_by_set'][0]} to "
          f"{t['planned_arrival_shift_range_by_set'][1]} by set); equal to money_time.json departure_v2")
    if not args.check:
        args.out.write_text(text, encoding='utf-8')
        print(f'wrote {args.out}')
        return 0
    old = dict(leaves(json.loads(args.out.read_text(encoding='utf-8'))))
    new = dict(leaves(doc))
    diff = sorted(k for k in old.keys() | new.keys() if old.get(k, ...) != new.get(k, ...))
    print(f'{len(new)} values rebuilt, {len(old)} in {args.out.name}: {len(diff)} differ')
    for k in diff:
        print(f'  {k}: file {old.get(k, "(missing)")!r}, rebuilt {new.get(k, "(missing)")!r}')
    return 1 if diff else 0


if __name__ == '__main__':
    sys.exit(main())
