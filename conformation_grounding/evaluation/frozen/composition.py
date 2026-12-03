import json, math, re, copy
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

def distance(a, b):
    return math.sqrt(sum((float(x) - float(y)) ** 2 for x, y in zip(a, b)))

def angle(a, b):
    u = [y - x for x, y in zip(a[0], a[1])]
    v = [y - x for x, y in zip(b[0], b[1])]
    cross = [u[1]*v[2]-u[2]*v[1], u[2]*v[0]-u[0]*v[2], u[0]*v[1]-u[1]*v[0]]
    return math.degrees(math.atan2(math.sqrt(sum(x*x for x in cross)), sum(x*y for x, y in zip(u, v))))

def scalar_sign(value, angular=False):
    if (angular and abs(value) <= 1) or value == 0:
        return 'stable'
    return 'increased' if value > 0 else 'decreased'

def reconstruct(request):
    task = request['task']
    payload = json.loads(request['prompt'].split('\nInput:\n')[1])
    values = {}
    for state in ('A', 'B'):
        data = payload.get(state)
        if data is None:
            values[state] = None
            continue
        if task == 'interface_BSA':
            values[state] = math.fsum(data['SASA_monomers']) - data['SASA_complex']
            continue
        if 'coordinates' not in data:
            vals, = data.values()
        elif task.startswith('contact_'):
            vals = [distance(*(data['coordinates'][a] for a in q['atoms'])) for q in payload['queries']]
        elif task == 'interface_angle':
            xyz = data['coordinates']
            vals = [angle([xyz[a] for a in x], [xyz[a] for a in y]) for x in payload['fragments']['X'] for y in payload['fragments']['Y']]
        else:
            xyz = data['coordinates']
            vals = [distance(xyz[a], xyz[b]) for a in payload['regions']['X'] for b in payload['regions']['Y']]
        values[state] = min(vals) if task == 'interface_angle' else sum(x < 8 for x in vals) if task == 'interface_count' else vals
    a, b = values['A'], values['B']
    complete = a is not None and b is not None
    if task == 'contact_ranking':
        delta = [y-x for x, y in zip(a, b)] if complete else [None]*3
        rank = [payload['queries'][i]['id'] for i in sorted(range(3), key=lambda i: -abs(delta[i]))] if complete else None
        return dict(distances_A=a if a is not None else [None]*3, distances_B=b if b is not None else [None]*3,
                    delta_B_minus_A=delta, ranking=rank, abstain=not complete)
    if task == 'contact_conjunction':
        ca = all(x < 8 for x in a) if a is not None else None
        cb = all(x < 8 for x in b) if b is not None else None
        change = ('retained' if ca else 'gained') if cb else ('lost' if ca else 'absent')
        return dict(all_A=ca, all_B=cb, change=change if complete else None,
                    distances_A=a if a is not None else [None]*3, distances_B=b if b is not None else [None]*3, abstain=not complete)
    delta = b-a if complete else None
    return dict(value_A=a, value_B=b, delta_B_minus_A=delta,
                change=scalar_sign(delta, task == 'interface_angle') if complete else None, abstain=not complete)

def equivalent(actual, expected, tolerance):
    if type(expected) is dict:
        return type(actual) is dict and set(actual) == set(expected) and all(equivalent(actual[k], v, tolerance) for k, v in expected.items())
    if type(expected) is list:
        return type(actual) is list and len(actual) == len(expected) and all(equivalent(a, b, tolerance) for a, b in zip(actual, expected))
    if type(expected) in (int, float):
        return type(actual) in (int, float) and math.isfinite(actual) and abs(actual - expected) <= tolerance
    return type(actual) is type(expected) and actual == expected

def assess(pred, target, task, angle_tolerance=1.):
    schema = isinstance(pred, dict) and set(pred) == set(target) and type(pred.get('abstain')) is bool
    def number_or_null(v):
        return v is None or (type(v) in (int, float) and math.isfinite(v))
    if schema:
        for key, value in pred.items():
            if key in ('distances_A', 'distances_B') or (key == 'delta_B_minus_A' and task == 'contact_ranking'):
                schema = schema and type(value) is list and len(value) == 3 and all(number_or_null(v) for v in value)
            elif key in ('value_A', 'value_B', 'delta_B_minus_A'):
                schema = schema and number_or_null(value) and (task != 'interface_count' or value is None or type(value) is int)
            elif key in ('all_A', 'all_B'):
                schema = schema and (value is None or type(value) is bool)
            elif key == 'ranking':
                schema = schema and (value is None or type(value) is list and len(value) == 3 and all(type(v) is str for v in value) and set(value) == {'P', 'Q', 'R'})
            elif key == 'change':
                domain = ('gained', 'lost', 'retained', 'absent') if task == 'contact_conjunction' else ('increased', 'decreased', 'stable')
                schema = schema and (value is None or value in domain)
    numeric_keys = ['distances_A', 'distances_B'] if task.startswith('contact_') else ['value_A', 'value_B', 'delta_B_minus_A']
    if task == 'contact_ranking':
        numeric_keys.append('delta_B_minus_A')
    label_keys = [k for k in target if k not in numeric_keys]
    tol = .5 if task.startswith('contact_') else angle_tolerance if task == 'interface_angle' else 0 if task == 'interface_count' else 1.
    # Count evidence is explicitly integer, not just an exactly equal real number.
    ints = task != 'interface_count' or (schema and all(target[k] is None or type(pred[k]) is int for k in numeric_keys))
    label = schema and all(equivalent(pred[k], target[k], 0) for k in label_keys)
    numbers = schema and ints and all(equivalent(pred[k], target[k], tol) for k in numeric_keys)
    return dict(schema_valid=bool(schema), labels_correct=bool(label), evidence_correct=bool(numbers), complete_correct=bool(label and numbers))
