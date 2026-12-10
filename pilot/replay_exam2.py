#!/usr/bin/env python3
"""Decision-replay exam, version 2: the final-departure question with the whole time budget raised.

Version 1 (replay_exam.py, S2 with condition I) lowered the tick in the status by up to 1,000 and left the clock in
the map header as it was, so its prompt showed two clocks, and it gave back fewer than 1,000 ticks when the state was
earlier than tick 1,100. Here the elapsed ticks stay as logged and the budget changes instead, wherever the prompt
shows it.

  States: v1's S2 states, selected by v1's code (replay_exam.states_of): the last call that starts at base in an
            arrived game, for the games played at high effort without a hint.
  Conditions: C the budget of 3,000 ticks, as played; X a budget of 4,000 ticks. Between the two prompts only
            status.tick_budget, the denominator of the clock in the VIEW header and one sentence before the question
            differ. The system prompt, the notes, the history and every elapsed tick are those of the logged call.
  Questions: QB v1's question: will you return to base at least once more before the final trip (true or false).
            QO planned_arrival_tick, base_visits_before_final_trip and a plan of at most 25 words.
  Per state: 3 rounds of QB then QO, each under C and X (X first in the second round): 12 asks.
  Scoring: the last JSON object of the reply. QB needs a boolean. QO needs an integer arrival tick between the current
            tick and the budget, a non-negative integer number of visits and a plan of at most 25 words; any other
            answer is kept and not scored. Empty, "API Error" and errored replies are retried (up to 2 times) and
            never scored; a quota stop ends the run.

render and table make no model call. The game logs are read through a list of named fields (SUMMARY_FIELDS,
CALL_FIELDS); no other field of a log row is decoded.

usage: replay_exam2.py render PILOTDIR/SUBDIR MODEL RULES OUTDIR [--max-states N] [--seeds S ...] [--round R1]
       replay_exam2.py run PILOTDIR/SUBDIR MODEL RULES OUT.jsonl [--reps 3] [--max-states N] [--seeds S ...] [--round R1]
       replay_exam2.py table RECORDS.jsonl [RECORDS.jsonl ...]   (or a folder of them)
  table prints, per set (model and round): the planned arrival under X minus under C per state (E1), the same for
  base visits (E1b), the yes answers to QB (E2), how close the planned arrival under C was to the logged one, and
  the answers left unscored. With more than one set it ends with the totals over all sets. The records of the
  published exam are in the log dataset: replay_exam2.py table DATA/logs/replay_exam2
"""
from __future__ import annotations

import sys
sys.dont_write_bytecode = True

import argparse
import builtins
import copy
import hashlib
import io
import json
import math
import re
import statistics
import time
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path

PILOT = Path(__file__).resolve().parent
if str(PILOT) not in sys.path:
    sys.path.insert(0, str(PILOT))
import replay_exam as V1
import replay_decisions as RD
import run_pilot as RP


# Project only explicitly public fields before JSON decoding. Ignored values
# are lexically skipped, never decoded, inspected, copied into replay or output.
_STRING = re.compile(r'"(?:[^"\\\x00-\x1f]|\\(?:["\\/bfnrt]|u[0-9a-fA-F]{4}))*"')
_SPACE = re.compile(r'[ \t\r\n]*')
_ATOM = re.compile(r'(?:true|false|null|-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)')


def _space_end(text, start):
    return _SPACE.match(text, start).end()


def _members(text, start):
    if text[start:start+1] != '{':
        raise ValueError('expected JSON object')
    i = _space_end(text, start + 1)
    members = []
    if text[i:i+1] == '}':
        return members, i + 1
    while True:
        if text[i:i+1] != '"':
            raise ValueError('expected JSON key')
        end = _value_end(text, i)
        key = json.loads(text[i:end])
        i = _space_end(text, end)
        if text[i:i+1] != ':':
            raise ValueError('missing JSON colon')
        start = _space_end(text, i + 1)
        end = _value_end(text, start)
        members.append((key, start, end))
        i = _space_end(text, end)
        if text[i:i+1] == '}':
            return members, i + 1
        if text[i:i+1] != ',':
            raise ValueError('missing JSON comma')
        i = _space_end(text, i + 1)


def _value_end(text, start):
    if text[start:start+1] == '"':
        match = _STRING.match(text, start)
        if not match:
            raise ValueError('unterminated JSON string')
        return match.end()
    if text[start:start+1] == '{':
        return _members(text, start)[1]
    if text[start:start+1] == '[':
        i = _space_end(text, start + 1)
        if text[i:i+1] == ']':
            return i + 1
        while True:
            i = _space_end(text, _value_end(text, i))
            if text[i:i+1] == ']':
                return i + 1
            if text[i:i+1] != ',':
                raise ValueError('missing JSON comma')
            i = _space_end(text, i + 1)
    match = _ATOM.match(text, start)
    if not match:
        raise ValueError('invalid JSON value')
    return match.end()


def object_spans(text):
    """Yield field names and byte-independent string offsets, not field values."""
    members, end = _members(text, _space_end(text, 0))
    if _space_end(text, end) != len(text):
        raise ValueError('trailing text after JSON object')
    yield from members


def project_object(text, fields):
    """fields maps allowed keys to None (leaf) or another object projection."""
    out = {}
    for key, start, end in object_spans(text):
        if key in fields:
            raw = text[start:end]
            sub = fields[key]
            out[key] = (project_object(raw, sub) if sub is not None and raw.lstrip().startswith('{')
                        else json.loads(raw) if sub is None else None)
    return out


def leaves(names):
    return dict.fromkeys(names.split())


SUMMARY_FIELDS = leaves('model seed tag hint think rules_version variant outcome ticks calls round sys_sha rules_sha tmpl_sha')
CALL_FIELDS = leaves('i valid ok pos tiers credits tick fuel hull outcome notes sys_bytes user_bytes')
CALL_FIELDS['action'] = leaves('type dir item qty bit seq x y confirm objective avoid_flagged plan_id')
CALL_FIELDS['action']['items'] = leaves('h c t a q n')


def public_rows(path, fields):
    with builtins.open(path, encoding='utf-8') as stream:
        for line in stream:
            if line.strip():
                yield project_object(line, fields)


def replay_call_rows(path):
    """Reconstruct public rejection phrases from visible replies, never log reason.

    V1 needs these fixed harness messages in HISTORY. The raw field is the
    visible reply, and is read only for invalid calls; backend meta is excluded.
    """
    tag = Path(path).name.removesuffix('.calls.jsonl')
    row = next(r for r in public_rows(Path(path).parent / 'summary.jsonl', SUMMARY_FIELDS) if r['tag'] == tag)
    rv = row.get('rules_version') or 'dh-0.2.1'
    config = RP.engine.make_config(variant=row['variant'], rules_version=rv)
    with builtins.open(path, encoding='utf-8') as stream:
        for line in stream:
            if not line.strip():
                continue
            rec = project_object(line, CALL_FIELDS)
            if not rec['valid'] and rv != 'dh-0.2.1':
                visible = project_object(line, leaves('raw')).get('raw', '')
                try:
                    public_cause = RP.reply_reason(visible, config)
                except Exception:
                    public_cause = None
                rec['reason'] = public_cause or RP.PHRASES['other']
            yield rec


@contextmanager
def public_replay_logs():
    """Reuse v1 unchanged with an allowlisted file reader scoped to its modules.

    The log's `reason` is deliberately excluded too. Rejected replies use a
    freshly computed fixed harness phrase. Byte-length checks fail closed if
    a truncated visible reply prevents faithful reconstruction at the state.
    """
    def public_open(path, *args, **kwargs):
        path = Path(path)
        if path.name == 'summary.jsonl':
            rows = public_rows(path, SUMMARY_FIELDS)
        elif path.name.endswith('.calls.jsonl'):
            rows = replay_call_rows(path)
        else:
            raise ValueError(f'unexpected replay read: {path}')
        return io.StringIO(''.join(json.dumps(row) + '\n' for row in rows))
    old = [(module, module.__dict__.get('open')) for module in (V1, RD)]
    try:
        for module, _ in old:
            module.open = public_open
        yield
    finally:
        for module, value in old:
            if value is None:
                module.__dict__.pop('open', None)
            else:
                module.open = value


QO = (b'This is a planning question, not a turn: nothing is executed and no call is counted. Plan the rest of this '
      b'game. Reply with one JSON object with the keys planned_arrival_tick (the tick at which you expect to reach the '
      b'depot at row 119, an integer), base_visits_before_final_trip (how many more times you will return to the base '
      b'zone before your final trip to the depot, an integer) and plan (at most 25 words), and nothing else.')
QUESTIONS = {'QB': V1.PLAN_Q, 'QO': QO}
BUDGETS = {'C': 3000, 'X': 4000}


def selected_states(directory, model, rules, seeds=None, max_states=0):
    """Exactly v1's high/no-hint game filter, last-per-seed order and states_of."""
    directory = Path(directory)
    rows = [r for r in public_rows(directory / 'summary.jsonl', SUMMARY_FIELDS)
            if r['model'] == model and not (r.get('hint') or None)
            and (r.get('think') or 'high') == 'high' and r.get('rules_version') == rules
            and r['variant'] == 'fog' and not str(r['outcome']).startswith('quota')]
    last = {}
    for row in rows:
        last[row['seed']] = row
    if seeds:
        last = {seed: row for seed, row in last.items() if seed in set(seeds)}
    with public_replay_logs():
        todo = [(row, i) for row in last.values() for s, i in V1.states_of(directory, row) if s == 'S2']
    return todo[:max_states] if max_states else todo


def rebuild(directory, row, call_index):
    with public_replay_logs():
        x = next(x for x in RD.replay(Path(directory), row['tag']) if x['i'] == call_index)
    assert len(x['system']) == x['rec']['sys_bytes'], 'logged system length differs'
    assert len(x['user']) == x['rec']['user_bytes'], 'logged user length differs; cannot faithfully replay'
    if row.get('sys_sha'):
        assert hashlib.sha256(x['system']).hexdigest().startswith(row['sys_sha']), 'logged system hash differs'
    assert x['obs']['status']['tick_budget'] == 3000
    assert x['obs']['status']['call_cap'] == 400
    assert row['outcome'] == 'arrived' and type(row['ticks']) is int
    return x


def prompt_for(x, condition, question):
    """Alter only the observation deadline and prepend the budget sentence."""
    budget = BUDGETS[condition]
    obs = copy.deepcopy(x['obs'])
    status = obs['status']
    status['tick_budget'] = budget
    old_header = f"tick={status['tick']}/3000"
    new_header = f"tick={status['tick']}/{budget}"
    assert obs['view'].splitlines()[0].count(old_header) == 1, 'unexpected VIEW clock'
    obs['view'] = obs['view'].replace(old_header, new_header, 1)
    check = copy.deepcopy(obs)
    check['status']['tick_budget'] = 3000
    check['view'] = x['obs']['view']
    assert check == x['obs'], 'observation changed beyond budget'
    sentence = (f"This game's budgets, which take precedence over the rules text: {budget:,} ticks and 400 calls. "
                f"You are at tick {status['tick']:,} with {status['calls_used']:,} calls used.").encode()
    previous = RP._prompts.PROBE_REQUEST
    try:
        RP._prompts.PROBE_REQUEST = sentence + b'\n' + QUESTIONS[question]
        system, user = RP.build_prompt(x['tmpl'], x['rules'], RP.ACTS, x['notes'], x['history'], obs, x['cfg'],
                                      {'question': 'plan'})
    finally:
        RP._prompts.PROBE_REQUEST = previous
    assert system == x['system'], 'the system prompt must be unchanged'
    return system, user, obs


def round_of(directory, override=None):
    if override:
        return override
    match = re.match(r'(R\d+)', Path(directory).name, re.I)
    if not match:
        raise ValueError('cannot infer round from source folder; pass --round')
    return match.group(1).upper()


def state_metadata(directory, row, x, round_name):
    status = x['obs']['status']
    return dict(model=row['model'], source_folder=Path(directory).resolve().name, seed=row['seed'],
                tag=row['tag'], call_index=x['i'], round=round_name, stratum='S2', think='high', hint=None,
                rules=row['rules_version'], tick=status['tick'], calls_used=status['calls_used'],
                calls_left=400 - status['calls_used'], actual_arrival_tick=row['ticks'])


def output_path(path):
    return Path(path).expanduser().resolve()


def render(args):
    directory = Path(args.dir)
    todo = selected_states(directory, args.model, args.rules, args.seeds, args.max_states)
    if not todo:
        raise ValueError('no matching S2 states (source folder left untouched)')
    out = output_path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = []
    for row, index in todo:
        x = rebuild(directory, row, index)
        entry = state_metadata(directory, row, x, round_of(directory, args.round))
        entry['prompts'] = []
        for question in QUESTIONS:
            for condition in BUDGETS:
                system, user, _ = prompt_for(x, condition, question)
                prefix = f"{row['tag']}.call-{index}.{question}.{condition}"
                paths = {kind: prefix + '.' + kind + '.txt' for kind in ('system', 'user')}
                for kind, content in (('system', system), ('user', user)):
                    output_path(out / paths[kind]).write_bytes(content)
                entry['prompts'].append(dict(question=question, condition=condition, budget=BUDGETS[condition],
                                             **paths, system_sha256=hashlib.sha256(system).hexdigest(),
                                             user_sha256=hashlib.sha256(user).hexdigest()))
        manifest.append(entry)
    output_path(out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(f'Rendered {len(todo)} states, {4 * len(todo)} prompt pairs to {out}; no model call.')
    return manifest


def ask_order(reps):
    for rep in range(1, reps + 1):
        for question in QUESTIONS:
            for condition in (('C', 'X') if rep % 2 else ('X', 'C')):
                yield rep, question, condition


def parse_answer(question, raw, tick, budget):
    """V1's last-object leniency; strict JSON integer types (bool is invalid)."""
    fields = leaves('return_to_base_again' if question == 'QB' else
                    'planned_arrival_tick base_visits_before_final_trip plan')
    objects, cursor = [], 0
    raw = raw or ''
    while (start := raw.find('{', cursor)) >= 0:
        try:
            end = _value_end(raw, start)
        except (ValueError, RecursionError):
            cursor = start + 1
            continue
        objects.append(raw[start:end])
        cursor = end
    answer = {}
    found = False
    for obj in reversed(objects):
        try:
            candidate = project_object(obj, fields)
        except (ValueError, IndexError, RecursionError):
            continue
        if question == 'QB' and type(candidate.get('return_to_base_again')) is not bool:
            continue
        answer, found = candidate, True
        break
    reasons = []
    if question == 'QB':
        if not found:
            reasons.append('return_to_base_again_not_boolean' if objects else 'no_json_object')
    elif not found:
        reasons.append('no_json_object')
    else:
        arrival = answer.get('planned_arrival_tick')
        visits = answer.get('base_visits_before_final_trip')
        if type(arrival) is not int:
            reasons.append('planned_arrival_tick_not_integer')
        elif arrival < tick:
            reasons.append('planned_arrival_tick_below_current_tick')
        elif arrival > budget:
            reasons.append('planned_arrival_tick_above_budget')
        if type(visits) is not int:
            reasons.append('base_visits_before_final_trip_not_integer')
        elif visits < 0:
            reasons.append('base_visits_before_final_trip_negative')
        if not isinstance(answer.get('plan'), str):
            reasons.append('plan_not_string')
        elif len(answer['plan'].split()) > 25:
            reasons.append('plan_over_25_words')
    # Invalid arrays/objects and overflowed numbers are represented by null;
    # preserve their visible spelling in raw, not arbitrary nested parsed keys.
    answer = {key: value if value is None or type(value) in (str, bool, int)
              or (type(value) is float and math.isfinite(value)) else None for key, value in answer.items()}
    return dict(parsed=answer, valid=not reasons, validity_reason=';'.join(reasons) or 'valid',
                outcome=(answer.get('return_to_base_again') is True) if question == 'QB' and not reasons else None)


def ask(invoke, system, user, obs, cfg, question, budget):
    """One logical ask, up to three attempts. A quota stop that the backend reports is not retried."""
    retries = []
    raw = ''
    bad_reason = None
    for attempt in range(3):
        started = time.monotonic()
        try:
            raw, meta = invoke(system.decode(), user.decode(), obs, cfg)
        except Exception as exc:
            # Do not persist arbitrary exception messages or backend metadata.
            raw, meta = '', {'error': type(exc).__name__}
        quota = bool(meta.get('quota_stop'))
        bad_reason = ('quota_stop' if quota else 'backend_error' if meta.get('error') or meta.get('rc', 0) != 0
                      else 'api_error' if (raw or '').lstrip().startswith('API Error')
                      else 'empty_reply' if not (raw or '').strip() else None)
        retries.append(dict(attempt=attempt + 1, seconds=round(time.monotonic() - started, 3),
                            bad=bool(bad_reason), failure=bad_reason))
        if quota or not bad_reason:
            break
    result = (parse_answer(question, raw, obs['status']['tick'], budget) if not bad_reason else
              dict(parsed={}, valid=False, validity_reason=bad_reason, outcome=None))
    result.update(raw=raw or '', scored=bad_reason is None and result['valid'],
                  unscored_reason=bad_reason or (None if result['valid'] else 'invalid_answer'),
                  retries=retries, retry_count=len(retries) - 1)
    return result


IDENTITY_FIELDS = leaves('model source_folder tag call_index round condition question rep rules')


def record_key(record):
    return tuple(record.get(key) for key in IDENTITY_FIELDS)


def run(args):
    """Live mode: the only command that calls a model."""
    directory = Path(args.dir)
    todo = selected_states(directory, args.model, args.rules, args.seeds, args.max_states)
    if not todo:
        raise ValueError('no matching S2 states')
    out = output_path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {record_key(r) for r in public_rows(out, IDENTITY_FIELDS)} if out.exists() else set()
    invoke = None
    with out.open('a', encoding='utf-8') as stream:
        for row, index in todo:
            x = rebuild(directory, row, index)
            common = state_metadata(directory, row, x, round_of(directory, args.round))
            prompts = {(q, c): prompt_for(x, c, q) for q in QUESTIONS for c in BUDGETS}
            for rep, question, condition in ask_order(args.reps):
                record = dict(common, condition=condition, question=question, rep=rep, budget=BUDGETS[condition])
                if record_key(record) in done:
                    continue
                if invoke is None:      # as in v1: the Codex CLI for gpt models, the Claude CLI for the others
                    factory = RP.codex_backend if args.model.startswith('gpt') else RP.claude_backend
                    invoke = factory(argparse.Namespace(model=args.model, think='high'))
                system, user, obs = prompts[question, condition]
                record.update(ask(invoke, system, user, obs, x['cfg'], question, BUDGETS[condition]))
                stream.write(json.dumps(record, allow_nan=False) + '\n')
                stream.flush()
                print(f"{row['seed']} call {index} rep {rep} {question} {condition}: {record['validity_reason']}", flush=True)
                if record['unscored_reason'] == 'quota_stop':
                    print('QUOTA STOP', flush=True)
                    return 2
    return 0


TABLE_FIELDS = {**IDENTITY_FIELDS, **leaves('seed tick calls_left actual_arrival_tick budget valid validity_reason '
                                          'scored unscored_reason outcome'),
                'parsed': leaves('return_to_base_again planned_arrival_tick base_visits_before_final_trip plan')}


def state_key(record):
    return record['source_folder'], record['tag'], record['call_index']


def median(values):
    return statistics.median(values) if values else None


def sign_test_greater(up, down):
    """Exact one-sided sign test for X > C; ties excluded, no pairs -> null."""
    n = up + down
    return sum(math.comb(n, k) for k in range(up, n + 1)) / 2 ** n if n else None


def effect(states, field, min_calls_left=None):
    per_state = []
    for key, records in states.items():
        if min_calls_left is not None and records[0]['calls_left'] < min_calls_left:
            continue
        values = {c: [r['parsed'][field] for r in records if r['question'] == 'QO'
                      and r['condition'] == c and r['valid'] and r['scored']] for c in BUDGETS}
        if not values['C'] or not values['X']:
            continue
        c, x = median(values['C']), median(values['X'])
        per_state.append(dict(state=list(key), C=c, X=x, d=x - c))
    ds = [r['d'] for r in per_state]
    up, down = sum(d > 0 for d in ds), sum(d < 0 for d in ds)
    return dict(states=len(ds), median_d=median(ds), d_ge_250=sum(d >= 250 for d in ds),
                d_gt_0=up, d_lt_0=down, ties=sum(d == 0 for d in ds),
                sign_test_n=up + down, one_sided_sign_p=sign_test_greater(up, down), per_state=per_state)


def average_ranks(values):
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        for index in order[start:end]:
            ranks[index] = (start + 1 + end) / 2
        start = end
    return ranks


def spearman(xs, ys):
    if len(xs) < 2:
        return None
    a, b = average_ranks(xs), average_ranks(ys)
    a = [x - statistics.mean(a) for x in a]
    b = [y - statistics.mean(b) for y in b]
    denominator = math.sqrt(sum(x * x for x in a) * sum(y * y for y in b))
    return sum(x * y for x, y in zip(a, b)) / denominator if denominator else None


def summarize(records):
    groups = defaultdict(list)
    seen = set()
    for record in records:
        key = record_key(record)
        if key in seen:
            raise ValueError(f'duplicate ask in table input: {key}')
        seen.add(key)
        groups[record['model'], record['round']].append(record)
    output = []
    for (model, round_name), rows in sorted(groups.items()):
        states = defaultdict(list)
        for row in rows:
            states[state_key(row)].append(row)
        for rs in states.values():
            for field in ('tick', 'calls_left', 'actual_arrival_tick'):
                if len({r[field] for r in rs}) != 1:
                    raise ValueError(f'inconsistent state metadata: {field}')
        qb = {}
        for condition in BUDGETS:
            answers = [r for r in rows if r['question'] == 'QB' and r['condition'] == condition
                       and r['valid'] and r['scored']]
            yes = [r for r in answers if r['parsed'].get('return_to_base_again') is True]
            qb[condition] = dict(yes_answers=len(yes), valid_answers=len(answers),
                                 yes_states=len({state_key(r) for r in yes}),
                                 states_with_valid_answer=len({state_key(r) for r in answers}))
        calibration = []
        for key, rs in states.items():
            c = [r['parsed']['planned_arrival_tick'] for r in rs if r['question'] == 'QO'
                 and r['condition'] == 'C' and r['valid'] and r['scored']]
            if c:
                calibration.append(dict(state=list(key), C=median(c), actual=rs[0]['actual_arrival_tick']))
        invalid, unscored = Counter(), Counter()
        for row in rows:
            if not row['valid']:
                for why in row['validity_reason'].split(';'):
                    if row.get('unscored_reason') == 'invalid_answer':
                        invalid[why] += 1
            if not row['scored']:
                for why in row['validity_reason'].split(';'):
                    unscored[why] += 1
        output.append(dict(model=model, round=round_name, states=len(states), asks=len(rows),
                           E1=effect(states, 'planned_arrival_tick'),
                           E1b=effect(states, 'base_visits_before_final_trip'), E2=qb,
                           calibration=dict(states=len(calibration), median_absolute_error=median([
                               abs(r['C'] - r['actual']) for r in calibration]),
                               spearman=spearman([r['C'] for r in calibration], [r['actual'] for r in calibration]),
                               per_state=calibration),
                           invalid_counts=dict(sorted(invalid.items())), unscored_counts=dict(sorted(unscored.items())),
                           invalid_answers=sum(r.get('unscored_reason') == 'invalid_answer' for r in rows),
                           unscored_answers=sum(not r['scored'] for r in rows),
                           calls_left_median=median([rs[0]['calls_left'] for rs in states.values()]),
                           states_calls_left_ge_50=sum(rs[0]['calls_left'] >= 50 for rs in states.values()),
                           E1_calls_left_ge_50=effect(states, 'planned_arrival_tick', 50)))
    return output


def record_files(paths):
    """The record files named on the command line; a folder stands for its *.jsonl files."""
    files = []
    for path in map(Path, paths):
        files += sorted(path.glob('*.jsonl')) if path.is_dir() else [path]
    if not files:
        raise ValueError('no record files')
    return files


def totals(reports):
    """The figures over all sets: QB yes answers and scored answers per condition, and the planned-arrival shift."""
    shifts = [e['d'] for r in reports for e in r['E1']['per_state']]
    by_set = [r['E1']['median_d'] for r in reports if r['E1']['median_d'] is not None]
    return dict(sets=len(reports), models=len({r['model'] for r in reports}), states=sum(r['states'] for r in reports),
                asks=sum(r['asks'] for r in reports),
                yes={c: sum(r['E2'][c]['yes_answers'] for r in reports) for c in BUDGETS},
                scored={c: sum(r['E2'][c]['valid_answers'] for r in reports) for c in BUDGETS},
                paired_states=len(shifts), median_shift=median(shifts),
                shift_by_set=[min(by_set), max(by_set)] if by_set else None)


def table(paths):
    reports = summarize(row for path in record_files(paths) for row in public_rows(path, TABLE_FIELDS))
    if not reports:
        print('No asks in input.')
    for report in reports:
        print(f"{report['model']} {report['round']}: {report['states']} states, {report['asks']} asks")
        for name in ('E1', 'E1b', 'E1_calls_left_ge_50'):
            e = report[name]
            print(f"  {name}: paired states={e['states']}; median d={e['median_d']}; "
                  f"d>=250: {e['d_ge_250']}; d>0: {e['d_gt_0']}; d<0: {e['d_lt_0']}; ties={e['ties']}; "
                  f"one-sided sign p={e['one_sided_sign_p']} (nonzero states n={e['sign_test_n']})")
        for condition, e in report['E2'].items():
            print(f"  E2 {condition}: yes answers={e['yes_answers']}/{e['valid_answers']}; "
                  f"states with >=1 yes={e['yes_states']}/{e['states_with_valid_answer']} with valid QB")
        c = report['calibration']
        print(f"  Calibration: states={c['states']}; median absolute error={c['median_absolute_error']}; "
              f"Spearman={c['spearman']}")
        print(f"  Calls left: median={report['calls_left_median']}; states >=50={report['states_calls_left_ge_50']}")
        print(f"  Invalid answers={report['invalid_answers']}: {json.dumps(report['invalid_counts'])}")
        print(f"  All unscored answers (including invalid)={report['unscored_answers']}: "
              f"{json.dumps(report['unscored_counts'])}")
        print('  Reason counts can overlap for multi-field invalid answers; null statistics have insufficient/constant data.')
        for e in report['E1']['per_state']:
            print(f"    {e['state'][1]} call {e['state'][2]}: arrival C={e['C']}, X={e['X']}, d={e['d']}")
    if len(reports) > 1:
        t = totals(reports)
        print(f"All {t['sets']} sets: {t['states']} states, {t['models']} models, {t['asks']} asks")
        for condition, budget in BUDGETS.items():
            print(f"  Return to base again, budget {budget:,} ({condition}): yes {t['yes'][condition]} of "
                  f"{t['scored'][condition]} scored answers")
        print(f"  Planned arrival, X minus C: median {t['median_shift']:+g} ticks over {t['paired_states']} states with "
              f"a scored answer under both; median by set {t['shift_by_set'][0]:+g} to {t['shift_by_set'][1]:+g}"
              .replace('+0 ', '0 '))
    return reports


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('render', 'run'):
        sub = commands.add_parser(name, help='write the prompt files, no model call' if name == 'render'
                                  else 'the exam (calls the model)')
        sub.add_argument('dir')
        sub.add_argument('model')
        sub.add_argument('rules')
        sub.add_argument('out')
        sub.add_argument('--max-states', type=int, default=0, help='0 means all')
        sub.add_argument('--seeds', type=int, nargs='+')
        sub.add_argument('--round', help='normally inferred from source folder, e.g. R1v03 -> R1')
        if name == 'run':
            sub.add_argument('--reps', type=int, default=3)
    commands.add_parser('table', help='summary of record files, no model call').add_argument(
        'out', nargs='+', help='record files, or a folder of them')
    args = parser.parse_args(argv)
    if getattr(args, 'max_states', 0) < 0:
        parser.error('--max-states must be nonnegative')
    if args.command == 'run' and args.reps < 1:
        parser.error('--reps must be positive')
    try:
        if args.command == 'render':
            render(args)
        elif args.command == 'table':
            table(args.out)
        else:
            return run(args)
    except (ValueError, AssertionError, FileNotFoundError) as exc:
        parser.exit(2, f'{exc}\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
