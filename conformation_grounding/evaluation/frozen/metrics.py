import json, math, re, copy
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

def strict_object(text):
    def pairs(items):
        out = {}
        for key, value in items:
            if key in out:
                raise ValueError('duplicate_key')
            out[key] = value
        return out
    def constant(value):
        raise ValueError('non_finite_json_constant')
    if not isinstance(text, str):
        raise ValueError('not_text')
    value = json.loads(text, object_pairs_hook=pairs, parse_constant=constant)
    if not isinstance(value, dict):
        raise ValueError('not_object')
    return value

def finite(value):
    return type(value) in (int, float) and math.isfinite(value)

def near(value, expected, tolerance):
    return finite(value) and abs(value - expected) <= tolerance + 1e-10

def atom_pair(value, expected):
    return (isinstance(value, list) and len(value) == 2
            and all(isinstance(x, str) for x in value)
            and len(set(value)) == 2 and set(value) == set(expected))

def describe(rows, field):
    rows = [r for r in rows if r.get(field) is not None]
    groups = defaultdict(list)
    for r in rows:
        groups[r['group']].append(float(r[field]))
    values = np.array([np.mean(groups[k]) for k in sorted(groups)])
    ci = None
    # Two-family supplements remain descriptive; do not imply reliable inference.
    if len(values) >= 8:
        rng = np.random.default_rng(20261113)
        boot = values[rng.integers(0, len(values), (5000, len(values)))].mean(1)
        ci = np.quantile(boot, [.025, .975]).tolist()
    return dict(success=sum(bool(r[field]) for r in rows), denominator=len(rows),
                micro=float(np.mean([r[field] for r in rows])) if rows else None,
                groups=len(values), group_macro=float(values.mean()) if rows else None,
                group_bootstrap_ci95=ci,
                ci_note=None if ci else 'No interval: fewer than eight independent groups.')

def difference(a, b, field):
    """Matched B-minus-A difference, resampling entire conservative groups."""
    left = {r['question_id']: r for r in a}
    right = {r['question_id']: r for r in b}
    assert left.keys() == right.keys()
    groups = defaultdict(list)
    for qid, y in right.items():
        x = left[qid]
        assert x['group'] == y['group']
        if x.get(field) is None or y.get(field) is None:
            continue
        groups[x['group']].append(float(y[field]) - float(x[field]))
    vals = np.array([np.mean(groups[g]) for g in sorted(groups)])
    ci = None
    if len(vals) >= 8:
        rng = np.random.default_rng(20261113)
        boots = vals[rng.integers(0, len(vals), (5000, len(vals)))].mean(1)
        ci = np.quantile(boots, [.025, .975]).tolist()
    return dict(questions=sum(map(len, groups.values())), groups=len(groups),
                macro_delta=float(vals.mean()) if len(vals) else None,
                paired_group_bootstrap_ci95=ci)

METRICS = ('json_valid', 'schema_valid', 'labels_correct', 'change_correct',
           'distances_correct', 'witnesses_correct', 'complete_answer_correct',
           'missing', 'at_token_limit')

def summarize(rows):
    by_condition = defaultdict(list)
    for row in rows:
        by_condition[row['condition']].append(row)
    return {c: {k: describe(v, k) for k in METRICS} for c, v in sorted(by_condition.items())}

def single_pairs(rows):
    by_q = defaultdict(dict)
    for row in rows:
        if row['condition'] in ('single_A', 'single_B'):
            by_q[row['question_id']][row['condition']] = row
    result = []
    for qid, states in by_q.items():
        assert set(states) == {'single_A', 'single_B'}
        a, b = states['single_A'], states['single_B']
        r = dict(question_id=qid, group=a['group'], condition='single_both_states')
        for k in METRICS:
            r[k] = None if a[k] is None or b[k] is None else (
                bool(a[k] or b[k]) if k in ('missing', 'at_token_limit') else bool(a[k] and b[k]))
        result.append(r)
    return result
