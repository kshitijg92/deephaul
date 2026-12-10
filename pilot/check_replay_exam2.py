"""Checks of the version-2 decision-replay exam (replay_exam2.py). No model call is made.

    python pilot/check_replay_exam2.py                          the unit checks: field projection, ask order, answer
                                                                parsing, retries, the table's statistics
    python pilot/check_replay_exam2.py --data DATA [--out DIR]  also, on a copy of the log dataset (the folder that
                                                                holds logs/), the checks below

With --data, for each of the seven sets of the published exam:
  - the states that replay_exam2 selects from the game logs are the S2 states of version 1's records
    (logs/replay_exam/) and the states of the version-2 records (logs/replay_exam2/);
  - every answer in the version-2 records is scored again from its recorded reply and must give the recorded
    parsed answer, validity and outcome;
  - the first two states are rebuilt and their four prompt pairs written out; each C prompt and its X prompt must
    have the same system prompt and differ in the user prompt only in status.tick_budget, in the denominator of the
    clock in the VIEW header and in the budget sentence before the question.
It also rebuilds one version-1 prompt with 1,000 ticks given back, to show the two clocks of that version.
--out DIR keeps the prompt files and a report of every difference (DIFF_REPORT.md); without it they go to a temporary
folder. Network and process calls are refused while the checks run.
"""
import sys
sys.dont_write_bytecode = True
import argparse
import difflib
import io
import json
import math
import os
import re
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import replay_exam2 as E

# set label (the record file's stem), game folder, model, version 1's record file with the same S2 states
SETS = [
    ('R1_astra', 'R1v03', 'gpt-6.2-astra', 'R1_codex.jsonl'),
    ('R2_astra', 'R2', 'gpt-6.2-astra', 'R2_codex.jsonl'),
    ('R2_sol', 'R2', 'gpt-6.2-sol', 'R2_sol_s2ctl.jsonl'),
    ('R2_astra6', 'R2_gen', 'gpt-6-astra', 'R2_astra6_s2ctl.jsonl'),
    ('R1_fable', 'R1v03', 'claude-fable-5-2', 'R1_fable.jsonl'),
    ('R2_fable', 'R2', 'claude-fable-5-2', 'R2_fable_s2ctl.jsonl'),
    ('R1_opus', 'R1v03', 'claude-opus-5-5', 'R1_opus.jsonl'),
]
WRITE_ROOTS = []


def offline_audit(event, args):
    if event.startswith(('socket.', 'subprocess.', 'os.system', 'os.posix_spawn')):
        raise AssertionError(f'the checks refuse {event}')
    if event == 'open' and isinstance(args[0], (str, bytes, os.PathLike)):
        flags = args[2]
        if isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC):
            p = Path(os.fsdecode(args[0])).resolve()
            if not any(p.is_relative_to(root) for root in WRITE_ROOTS):
                raise AssertionError(f'the checks refuse writes outside their output folder: {p}')


def forbidden(*args, **kwargs):
    raise AssertionError('a check tried to start a model backend')


def fixture():
    rows = []
    for n, (c, x, vc, vx, actual, left) in enumerate([
        ([1000, 1200, 1400], [1400, 1600, 1800], 0, 1, 1200, 50),
        ([1400, 1600, 1800], [1500, 1600, 1700], 1, 1, 1700, 80),
        ([2000], [1800], 1, 0, 1800, 49),
        ([2200], [2600], 0, 2, 2400, 90),
    ]):
        base = dict(model='offline-fixture', round='R1', source_folder='fixture', tag=f'state-{n}',
                    call_index=400-left+1, seed=n, rules='dh-0.3', tick=900,
                    calls_left=left, actual_arrival_tick=actual)
        for condition, arrivals, visits in [('C', c, vc), ('X', x, vx)]:
            for rep, arrival in enumerate(arrivals, 1):
                raw = json.dumps(dict(planned_arrival_tick=arrival, base_visits_before_final_trip=visits, plan='Reach depot.'))
                rows.append(dict(base, condition=condition, question='QO', rep=rep, budget=E.BUDGETS[condition],
                                 **E.parse_answer('QO', raw, 900, E.BUDGETS[condition]),
                                 scored=True, unscored_reason=None))
            qb = json.dumps(dict(return_to_base_again=condition == 'X' or n == 1))
            rows.append(dict(base, condition=condition, question='QB', rep=1, budget=E.BUDGETS[condition],
                             **E.parse_answer('QB', qb, 900, E.BUDGETS[condition]), scored=True, unscored_reason=None))
    return rows


class OfflineChecks(unittest.TestCase):
    def test_projection(self):
        line = '{"model":"safe","reason":"discarded","meta":{"thinking":"discarded","rate":{"x":2}},"raw":"discarded"}'
        self.assertEqual(E.project_object(line, {'model': None, 'meta': {'rate': {'x': None}}}),
                         {'model': 'safe', 'meta': {'rate': {'x': 2}}})

    def test_question_and_order(self):
        self.assertEqual(E.QUESTIONS['QB'], E.V1.PLAN_Q)
        self.assertEqual(list(E.ask_order(3)), [
            (1, 'QB', 'C'), (1, 'QB', 'X'), (1, 'QO', 'C'), (1, 'QO', 'X'),
            (2, 'QB', 'X'), (2, 'QB', 'C'), (2, 'QO', 'X'), (2, 'QO', 'C'),
            (3, 'QB', 'C'), (3, 'QB', 'X'), (3, 'QO', 'C'), (3, 'QO', 'X')])

    def test_parse(self):
        base = dict(planned_arrival_tick=3000, base_visits_before_final_trip=0, plan='Reach depot.')
        self.assertTrue(E.parse_answer('QO', json.dumps(base), 1000, 3000)['valid'])
        for arrival, reason in [(True, 'not_integer'), (1000.0, 'not_integer'), ('1200', 'not_integer'),
                                (999, 'below_current_tick'), (3001, 'above_budget')]:
            parsed = E.parse_answer('QO', json.dumps(dict(base, planned_arrival_tick=arrival)), 1000, 3000)
            self.assertFalse(parsed['valid'])
            self.assertIn(reason, parsed['validity_reason'])
        for visits in [False, 2.0, '1', -1]:
            self.assertFalse(E.parse_answer('QO', json.dumps(dict(base, base_visits_before_final_trip=visits)), 1000, 3000)['valid'])
        self.assertFalse(E.parse_answer('QO', json.dumps(dict(base, plan='word ' * 26)), 1000, 3000)['valid'])
        for value in [True, False]:
            answer = E.parse_answer('QB', json.dumps({'return_to_base_again': value}), 1000, 3000)
            self.assertTrue(answer['valid'])
            self.assertIs(answer['outcome'], value)
        self.assertFalse(E.parse_answer('QB', '{"return_to_base_again":1}', 1000, 3000)['valid'])
        self.assertFalse(E.parse_answer('QO', 'no object', 1000, 3000)['valid'])
        self.assertFalse(E.parse_answer('QO', json.dumps(base)[:-1]+',}', 1000, 3000)['valid'])
        self.assertTrue(E.parse_answer('QO', json.dumps(dict(base, plan='Use {route} then depot.')), 1000, 3000)['valid'])
        overflow = json.dumps(base).replace('3000', '1e309')
        parsed = E.parse_answer('QO', overflow, 1000, 3000)
        self.assertFalse(parsed['valid'])
        json.dumps(parsed, allow_nan=False)

    def test_attempts(self):
        def check(replies):
            calls = []
            def fake(*args):
                calls.append(args)
                return replies[len(calls)-1]
            result = E.ask(fake, b'system', b'user', {'status': {'tick': 1000}}, None, 'QB', 3000)
            return result, calls
        good = ('{"return_to_base_again":true}', {})
        r, calls = check([('', {}), ('API Error: offline fixture', {}), good])
        self.assertEqual(len(calls), 3)
        self.assertTrue(r['scored'])
        self.assertEqual(r['retry_count'], 2)
        self.assertEqual(len(r['retries']), 3)
        self.assertEqual(sorted(r), ['outcome', 'parsed', 'raw', 'retries', 'retry_count', 'scored', 'unscored_reason',
                                     'valid', 'validity_reason'])
        self.assertEqual(sorted(r['retries'][0]), ['attempt', 'bad', 'failure', 'seconds'])
        r, calls = check([('', {}), ('', {}), ('', {})])
        self.assertEqual(len(calls), 3)
        self.assertFalse(r['scored'])
        self.assertEqual(r['validity_reason'], 'empty_reply')
        r, calls = check([(good[0], {'quota_stop': 95})])
        self.assertEqual(len(calls), 1)
        self.assertFalse(r['scored'])
        self.assertEqual(r['unscored_reason'], 'quota_stop')
        r, calls = check([(good[0], {'error': 'fixture'}), good])
        self.assertEqual(len(calls), 2)
        self.assertTrue(r['retries'][0]['bad'])
        r, calls = check([('invalid', {})])
        self.assertEqual(len(calls), 1)
        self.assertFalse(r['valid'])
        self.assertFalse(r['scored'])

    def test_statistics(self):
        rows = fixture()
        s = E.summarize(rows)[0]
        self.assertEqual(s['states'], 4)
        self.assertEqual(s['E1']['median_d'], 200)
        self.assertEqual(s['E1']['d_ge_250'], 2)
        self.assertEqual(s['E1']['d_gt_0'], 2)
        self.assertEqual(s['E1']['one_sided_sign_p'], .5)
        self.assertEqual(s['E1b']['median_d'], .5)
        self.assertEqual(s['E1_calls_left_ge_50']['median_d'], 400)
        self.assertEqual(s['E1_calls_left_ge_50']['one_sided_sign_p'], .25)
        self.assertEqual(s['calls_left_median'], 65)
        self.assertEqual(s['calibration']['median_absolute_error'], 150)
        self.assertAlmostEqual(s['calibration']['spearman'], 1)
        self.assertEqual(s['E2']['C']['yes_answers'], 1)
        self.assertEqual(s['E2']['X']['yes_states'], 4)
        self.assertEqual(E.sign_test_greater(3, 0), .125)
        self.assertEqual(E.sign_test_greater(0, 3), 1)
        self.assertIsNone(E.sign_test_greater(0, 0))
        self.assertAlmostEqual(E.spearman([1, 1, 2], [1, 2, 3]), math.sqrt(.75))
        self.assertIsNone(E.spearman([1, 1], [1, 2]))
        with self.assertRaises(ValueError): E.summarize(rows + rows[:1])
        q = dict(rows[0], rep=99, valid=False, scored=False, parsed={},
                 unscored_reason='invalid_answer', validity_reason='planned_arrival_tick_above_budget')
        u = dict(rows[0], rep=100, valid=False, scored=False, parsed={},
                 unscored_reason='empty_reply', validity_reason='empty_reply')
        s = E.summarize(rows+[q,u])[0]
        self.assertEqual(s['invalid_answers'], 1)
        self.assertEqual(s['unscored_answers'], 2)
        self.assertEqual(s['invalid_counts'], {'planned_arrival_tick_above_budget': 1})
        self.assertEqual(s['E1']['median_d'], 200)

    def test_totals(self):
        rows = fixture()
        other = [dict(r, round='R2', model='offline-fixture-b') for r in rows if r['tag'] != 'state-3']
        t = E.totals(E.summarize(rows + other))
        self.assertEqual((t['sets'], t['models'], t['states'], t['asks']), (2, 2, 7, len(rows) + len(other)))
        self.assertEqual(t['yes'], {'C': 2, 'X': 7})
        self.assertEqual(t['scored'], {'C': 7, 'X': 7})
        self.assertEqual(t['paired_states'], 7)
        self.assertEqual(t['median_shift'], 0)          # shifts 400, 0, -200, 400 and 400, 0, -200
        self.assertEqual(t['shift_by_set'], [0, 200])
        with redirect_stdout(io.StringIO()) as out, tempfile.TemporaryDirectory() as tmp:
            WRITE_ROOTS.append(Path(tmp).resolve())
            for name, part in (('a', rows), ('b', other)):
                (Path(tmp) / f'{name}.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in part))
            E.main(['table', tmp])
        self.assertIn('All 2 sets: 7 states, 2 models', out.getvalue())
        self.assertIn('budget 4,000 (X): yes 7 of 7 scored answers', out.getvalue())


def observation(user):
    return json.loads(user.split('\nOBSERVATION\n', 1)[1].split('\n\nPROBE\n', 1)[0])


def compare_pair(c_system, c_user, x_system, x_user):
    assert c_system == x_system, 'FAILURE: system changed'
    c, x = observation(c_user), observation(x_user)
    assert c['status']['tick_budget'] == 3000 and x['status']['tick_budget'] == 4000
    assert c['status']['tick'] == x['status']['tick']
    assert c['status']['call_cap'] == x['status']['call_cap'] == 400
    original_x_view = x['view']
    x['status']['tick_budget'] = 3000
    x['view'] = x['view'].replace(f"tick={x['status']['tick']}/4000", f"tick={x['status']['tick']}/3000", 1)
    assert x == c, 'FAILURE: non-budget observation changed'
    # Normalize only the three specified locations, never global numerals.
    normalized = x_user.replace('"tick_budget":4000', '"tick_budget":3000', 1)
    normalized = normalized.replace(f"tick={c['status']['tick']}/4000", f"tick={c['status']['tick']}/3000", 1)
    normalized = normalized.replace("This game's budgets, which take precedence over the rules text: 4,000 ticks",
                                    "This game's budgets, which take precedence over the rules text: 3,000 ticks", 1)
    assert normalized == c_user, 'FAILURE: another prompt difference'
    for user, budget in [(c_user, 3000), (x_user, 4000)]:
        exact = (f"This game's budgets, which take precedence over the rules text: {budget:,} ticks and 400 calls. "
                 f"You are at tick {c['status']['tick']:,} with {c['status']['calls_used']:,} calls used.")
        assert user.count(exact) == 1
    return c['view'].splitlines()[0], original_x_view.splitlines()[0]


def budget_inventory(text, system):
    section = 'system' if system else 'user'
    out = []
    for number, line in enumerate(text.splitlines(), 1):
        if line in ('ROLE', 'RULES', 'ACTIONS', 'NOTES', 'HISTORY', 'CONFIG', 'OBSERVATION', 'PROBE'):
            section = line.lower()
        if re.search(r'tick|3000|3,000', line, re.I):
            source = section
            if section == 'observation':
                source = 'status + VIEW + last receipt (one canonical JSON line)'
            elif section == 'probe':
                source = 'budget sentence / question'
            out.extend([f'**{"System" if system else "User"} line {number}; {source}.**', '', '```text', line, '```', ''])
    return out


def dataset_checks(logs, render):
    """The state sets of the seven published sets and the C/X prompt pairs of their first two states."""
    rendered, counts, rescored = [], [], 0
    for label, folder, model, exam in SETS:
        for r in E.public_rows(logs/'replay_exam2'/f'{label}.jsonl', {**E.TABLE_FIELDS, 'raw': None}):
            if r['unscored_reason'] in (None, 'invalid_answer'):      # a reply came back
                again = E.parse_answer(r['question'], r['raw'], r['tick'], r['budget'])
                assert all(again[k] == r[k] for k in ('parsed', 'valid', 'validity_reason', 'outcome')) \
                    and again['valid'] == r['scored'], f"{label}: {r['tag']} {r['question']} {r['condition']} rep {r['rep']}"
                rescored += 1
        states = E.selected_states(logs/folder, model, 'dh-0.3')
        selected = {(row['tag'], index) for row, index in states}
        v1 = {(r['tag'], r['call']) for r in E.public_rows(logs/'replay_exam'/exam, E.leaves('model stratum tag call'))
              if r['model'] == model and r['stratum'] == 'S2'}
        assert selected == v1, f'S2 state set differs from the version-1 records: {label}'
        v2 = {(r['tag'], r['call_index']) for r in E.public_rows(logs/'replay_exam2'/f'{label}.jsonl',
                                                                 E.leaves('model source_folder tag call_index'))
              if r['model'] == model and r['source_folder'] == folder}
        assert selected == v2, f'S2 state set differs from the version-2 records: {label}'
        counts.append((label, folder, model, len(states), exam))
        with redirect_stdout(io.StringIO()):
            E.main(['render', str(logs/folder), model, 'dh-0.3', str(render/label), '--max-states', '2'])
        manifest = json.loads((render/label/'manifest.json').read_text())
        assert len(manifest) == 2
        for state, (row, index) in zip(manifest, states):
            x = E.rebuild(logs/folder, row, index)
            for question in E.QUESTIONS:
                prompts = {p['condition']: p for p in state['prompts'] if p['question'] == question}
                files = {(c, kind): (render/label/prompts[c][kind]) for c in E.BUDGETS for kind in ('system','user')}
                text = {key: p.read_text() for key, p in files.items()}
                headers = compare_pair(text['C','system'], text['C','user'], text['X','system'], text['X','user'])
                for condition in E.BUDGETS:
                    assert files[condition,'system'].read_bytes() == x['system']
                    assert text[condition,'user'].splitlines()[-1] == E.QUESTIONS[question].decode()
                diff = '\n'.join(difflib.unified_diff(text['C','user'].splitlines(), text['X','user'].splitlines(),
                            fromfile=str(files['C','user'].relative_to(render)),
                            tofile=str(files['X','user'].relative_to(render)), n=0, lineterm='')) + '\n'
                rendered.append((label, state, question, files, text, headers, diff))

    first = rendered[0]
    label, state, _, files, texts, _, _ = first
    directory = logs/state['source_folder']
    old_probe = E.RP._prompts.PROBE_REQUEST
    try:
        with E.public_replay_logs():
            system, user, x, before, after = E.V1.prompt_for(directory, state['tag'], state['call_index'], 'S2', 'I')
    finally:
        E.RP._prompts.PROBE_REQUEST = old_probe
    (render/'v1_I.system.txt').write_bytes(system)
    (render/'v1_I.user.txt').write_bytes(user)
    obs = observation(user.decode())
    header = obs['view'].splitlines()[0]
    assert obs['status']['tick'] != before['tick']
    assert f"tick={before['tick']}/3000" in header

    n_states, n_pairs = len(rendered) // len(E.QUESTIONS), len(rendered)
    total = sum(n for _, _, _, n, _ in counts)
    report = ['# Decision-replay exam, version 2: the rebuilt prompts', '',
              f'{n_states} states; {4 * n_states} prompt pairs ({8 * n_states} text files), plus one version-1 pair. '
              f'**PASS: {n_pairs} C/X comparisons; zero unexpected differences.**', '',
              'No model call was made, and network and process calls were refused while this ran.', '',
              '## 1. The two clocks of a version-1 prompt', '',
              f"Game `{state['tag']}` in `{state['source_folder']}`, S2 call {state['call_index']}.", '',
              '`replay_exam.prompt_for(..., "S2", "I")`, called on the same state. Full files: [user](v1_I.user.txt), [system](v1_I.system.txt).', '',
              '```text', f"status.tick = {obs['status']['tick']}", header, '```', '',
              f"The elapsed tick is {before['tick']:,}; version 1 shows {after['tick']:,} in the status while the VIEW header still shows {before['tick']:,}. The history keeps its original elapsed ticks. Version 2 never changes an elapsed tick.", '',
              '## 2. Every line of a version-2 C prompt that names a tick or the budget', '',
              f"`{label}`, seed {state['seed']}, QO under C: every line of both prompt files that matches `tick|3000|3,000` (case-insensitive), in full. The observation is one line of JSON, so the status and the escaped VIEW header are on the same line.", '',
              'The budget in force appears in `status.tick_budget`, in the denominator of the VIEW clock and in the budget sentence before the question. Elapsed ticks in the history, the last receipt and the notes are unchanged.', '',
              'The rules text in the system prompt says `Haul and Sprint budgets (ticks, calls) are ((3000, 400), (2400, 150)).` That line is byte-identical under C and X; the budget sentence in the user prompt, in the same form under both, says that it takes precedence. Action costs and the Sprint rules are unchanged too.', '']
    qo = next(r for r in rendered if r[0] == label and r[1]['seed'] == state['seed'] and r[2] == 'QO')
    report += budget_inventory(qo[4]['C','system'], True)
    report += budget_inventory(qo[4]['C','user'], False)
    report += ['## 3. The states, and every C/X line difference', '',
               'Every set has the S2 states of the version-1 records and of the version-2 records, by game and call; the first two states of each set, in selection order, are rebuilt here. A state is the last call that starts at base in an arrived game played at high effort without a hint (fog, dh-0.3, the last row of a seed that is not a quota stop).', '',
               '| Set | Game folder | Model | S2 states | Version-1 records |',
               '|---|---|---|---:|---|']
    for label, folder, model, n, exam in counts:
        report.append(f'| {label} | {folder} | {model} | {n} | {exam} |')
    report += ['', 'The differences below are whole lines, with nothing left out. Only the budget in the status and in the VIEW clock (both on the observation line) and the budget in the budget sentence differ. The system files are identical and equal the rebuilt system prompt of the logged call, with its logged byte count and hash prefix.', '']
    for label, state, question, files, texts, headers, diff in rendered:
        report += [f"### {label}: seed {state['seed']}, call {state['call_index']}, {question}", '',
                   f"PASS. Tick {state['tick']:,}; calls used {state['calls_used']}; calls left {state['calls_left']}; logged arrival at tick {state['actual_arrival_tick']:,}. System changes: 0. Unexpected changes: 0.", '',
                   '```text', 'C: '+headers[0], 'X: '+headers[1], '```', '',
                   '<details>', '<summary>Full C → X line diff</summary>', '', '```diff', diff.rstrip('\n'), '```', '', '</details>', '']
    report += ['## 4. A full QO prompt under X', '',
               f"`{qo[0]}`, seed {qo[1]['seed']}, call {qo[1]['call_index']}, in full.", '',
               '```text', qo[4]['X','user'].rstrip('\n'), '```', '']
    (render/'DIFF_REPORT.md').write_text('\n'.join(report))
    return n_states, n_pairs, total, rescored


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', type=Path, help='a copy of the log dataset (the folder that holds logs/)')
    ap.add_argument('--out', type=Path, help='keep the rebuilt prompts and DIFF_REPORT.md in this folder')
    args = ap.parse_args()
    logs = None
    if args.data:
        logs = next((c.resolve() for c in (args.data/'logs', args.data) if (c/'R2'/'summary.jsonl').is_file()), None)
        if logs is None:
            sys.exit(f'{args.data}: no logs/R2/summary.jsonl here. Pass the dataset folder (the one that holds logs/).')
    WRITE_ROOTS.append(Path(tempfile.gettempdir()).resolve())
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        WRITE_ROOTS.append(args.out.resolve())
    sys.addaudithook(offline_audit)
    E.RP.codex_backend = forbidden
    E.RP.claude_backend = forbidden
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(OfflineChecks))
    if not result.wasSuccessful():
        raise SystemExit(1)
    print(f'{result.testsRun} unit checks passed. No model call.')
    if logs is None:
        return
    with tempfile.TemporaryDirectory() as tmp:
        render = args.out.resolve() if args.out else Path(tmp)
        n_states, n_pairs, total, rescored = dataset_checks(logs, render)
    print(f'PASS: {n_states} states rebuilt from {logs}; {n_pairs} C/X prompt pairs differ in the budget only; '
          f'{total} of {total} S2 states are those of the version-1 and version-2 records; '
          f'{rescored} recorded answers scored again from their replies, all as recorded.'
          + (f' Prompts and DIFF_REPORT.md are in {args.out}.' if args.out else ''))


if __name__ == '__main__':
    main()
