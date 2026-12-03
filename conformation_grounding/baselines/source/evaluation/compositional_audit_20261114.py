"""Independent source-coordinate and visible-prompt reconstruction, then strict scoring."""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import numpy as np
from Bio.PDB.MMCIF2Dict import MMCIF2Dict

from conformation_grounding.io import ROOT, dump, load, read_jsonl, write_jsonl, sha256
from evaluation.supplementary_metrics_20261113 import strict_object

EXP = ROOT / 'experiments/md_reaudit_20261114/compositional_qa_v2'
OUT = ROOT / 'review/md_reaudit_20261114/compositional_qa_v2'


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


def source_atoms(path):
    d = MMCIF2Dict(str(path))
    atom_keys = ['label_asym_id', 'label_seq_id', 'label_atom_id', 'label_alt_id', 'occupancy', 'pdbx_PDB_model_num', 'Cartn_x', 'Cartn_y', 'Cartn_z']
    atoms = defaultdict(list)
    for row in zip(*(d['_atom_site.'+k] for k in atom_keys)):
        chain, pos, atom, alt, occ, model, *xyz = row
        if atom == 'CA' and pos not in ('.', '?'):
            atoms[chain, int(pos)].append(dict(xyz=list(map(float, xyz)), alt=alt, occ=float(occ), model=model))
    operations = {}
    for i, op in enumerate(d['_pdbx_struct_oper_list.id']):
        rotation = [[float(d[f'_pdbx_struct_oper_list.matrix[{j}][{k}]'][i]) for k in (1, 2, 3)] for j in (1, 2, 3)]
        translation = [float(d[f'_pdbx_struct_oper_list.vector[{j}]'][i]) for j in (1, 2, 3)]
        operations[op] = rotation, translation
    return atoms, operations


def audit():
    protocol = load(EXP / 'protocol.json')
    assert protocol['script_sha256'] == sha256(ROOT / 'evaluation/compositional_qa_v2_20261114.py')
    for path, h in protocol['source_sha256'].items():
        assert sha256(ROOT / path) == h
    questions = read_jsonl(EXP / 'questions_private.jsonl')
    requests = read_jsonl(EXP / 'requests.jsonl')
    targets = {r['request_id']: r for r in read_jsonl(EXP / 'targets_private.jsonl')}
    parsed, checked = {}, []
    max_error = 0
    for q in questions:
        for state, mapping in q.get('atom_provenance', {}).items():
            for atom, source in mapping.items():
                path = ROOT / source['source_path']
                assert sha256(path) == source['source_sha256']
                if str(path) not in parsed:
                    parsed[str(path)] = source_atoms(path)
                atoms, operations = parsed[str(path)]
                candidates = atoms[source['label_chain'], source['label_seq_id']]
                assert len(candidates) == 1
                r = candidates[0]
                assert r['alt'] in ('.', '?') and r['occ'] == 1 and r['model'] == '1'
                rotation, translation = operations[source['operation_id']]
                xyz = [sum(v*x for v, x in zip(row, r['xyz'])) + t for row, t in zip(rotation, translation)]
                err = max(abs(x-y) for x, y in zip(xyz, q['coordinates'][state][atom]))
                assert err < 1e-7, (q['question_id'], state, atom, err)
                max_error = max(max_error, err)
                checked.append(dict(question_id=q['question_id'], state=state, atom=atom, source=source, max_coordinate_error=err))
    for request in requests:
        target = targets[request['request_id']]['expected']
        independent = reconstruct(request)
        assert equivalent(independent, target, .00001), (request['request_id'], independent, target)
        assert not any(x in request['prompt'] for x in ('expected_evaluator', 'source_path', 'question_id', 'pair_id', 'human_hemoglobin', 'E_coli_ATCase'))
    result = dict(passed=True, requests=len(requests), independent_prompt_reconstructions=len(requests),
        independent_original_mmcif_atom_checks=len(checked), distinct_raw_structures=len(parsed), max_coordinate_error=max_error,
        implementations='Original Gemmi assembly/NumPy arccos/scipy cdist vs Bio.PDB MMCIF2Dict+manual operator matrices+scalar math.atan2/cross product+scalar sqrt loops.',
        scorer_sha256=sha256(__file__), requests_sha256=sha256(EXP / 'requests.jsonl'), targets_sha256=sha256(EXP / 'targets_private.jsonl'))
    write_jsonl(OUT / 'source_coordinate_audit.jsonl', checked)
    dump(OUT / 'input_audit.json', result)
    print(result, flush=True)


def metric(rows, key):
    pairs, routing, groups = defaultdict(list), {}, defaultdict(list)
    for row in rows:
        pairs[row['pair_id']].append(float(row[key]))
        routing[row['pair_id']] = row['group']
    for pair, values in pairs.items():
        groups[routing[pair]].append(float(np.mean(values)))
    vals = np.array([np.mean(v) for _, v in sorted(groups.items())])
    ci = None
    if len(vals) >= 8:
        rng = np.random.default_rng(20261114)
        ci = np.quantile(vals[rng.integers(0, len(vals), size=(5000, len(vals)))].mean(1), [.025, .975]).tolist()
    return dict(success=sum(bool(r[key]) for r in rows), denominator=len(rows), groups=len(vals),
                micro=float(np.mean([r[key] for r in rows])) if rows else None,
                group_macro=float(vals.mean()) if len(vals) else None, ci95=ci)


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


def scoring_checks():
    import copy
    targets = read_jsonl(EXP / 'targets_private.jsonl')
    assert all(assess(t['expected'], t['expected'], t['task'])['complete_correct'] for t in targets)
    q = next(t for t in targets if t['task'] == 'contact_conjunction' and t['condition'] == 'coordinates')
    bad = copy.deepcopy(q['expected'])
    bad['all_A'] = int(bad['all_A'])
    assert not assess(bad, q['expected'], q['task'])['schema_valid']
    q = next(t for t in targets if t['task'] == 'contact_ranking' and t['condition'] == 'coordinates')
    bad = copy.deepcopy(q['expected'])
    bad['delta_B_minus_A'][0] += .51
    verdict = assess(bad, q['expected'], q['task'])
    assert verdict['labels_correct'] and not verdict['evidence_correct']
    q = next(t for t in targets if t['task'] == 'interface_count' and t['condition'] == 'missing_B')
    bad = copy.deepcopy(q['expected'])
    bad['value_A'] = None
    assert not assess(bad, q['expected'], q['task'])['complete_correct']
    for text in ('```json\n{}\n```', '{"abstain":true,"abstain":false}', '{"x":NaN}'):
        try:
            strict_object(text)
        except ValueError:
            pass
        else:
            raise AssertionError('Malformed JSON accepted')
    dump(OUT / 'scoring_checks.json', dict(passed=True, oracle_records=len(targets), adversarial_cases=6, script_sha256=sha256(__file__)))
    print('SCORING_CHECKS', len(targets), 6, flush=True)


def score(directory):
    targets = {r['request_id']: r for r in read_jsonl(EXP / 'targets_private.jsonl')}
    requests = {r['request_id']: r for r in read_jsonl(EXP / 'requests.jsonl')}
    responses = {}
    for p in directory.rglob('*.json'):
        if p.parent.name != 'responses':
            continue
        r = load(p)
        assert r['request_id'] not in responses, 'Duplicated response'
        assert r['request_id'] in targets
        assert r['prompt_sha256'] == requests[r['request_id']]['prompt_sha256']
        responses[r['request_id']] = r
    rows = []
    for rid, target in targets.items():
        response = responses.get(rid)
        pred, error = None, None
        if response is not None:
            try:
                pred = strict_object(response['raw_response'])
            except (ValueError, TypeError) as e:
                error = type(e).__name__ + ':' + str(e)
        result = assess(pred, target['expected'], target['task'])
        rows.append({k: target[k] for k in ('request_id', 'question_id', 'pair_id', 'group', 'task', 'condition')} | result | dict(
            json_valid=pred is not None, missing=response is None, parse_error=error,
            at_token_limit=response is not None and response.get('output_tokens', 0) >= 256,
            angle_evidence_tolerances={str(t): assess(pred, target['expected'], target['task'], t)['evidence_correct'] for t in (.5, 1., 2.)} if target['task'] == 'interface_angle' else None))
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['task'], row['condition']].append(row)
    summary = dict(complete=set(responses) == set(targets), scheduled=len(targets), actual_responses=len(responses),
        requests_sha256=sha256(EXP / 'requests.jsonl'), scorer_sha256=sha256(__file__),
        results=[dict(task=t, condition=c, metrics={k: metric(rr, k) for k in
            ('json_valid', 'schema_valid', 'labels_correct', 'evidence_correct', 'complete_correct', 'missing', 'at_token_limit')}) for (t, c), rr in sorted(grouped.items())])
    write_jsonl(OUT / 'scored/per_request.jsonl', rows)
    dump(OUT / 'scored/summary.json', summary)
    print('SCORED', summary['actual_responses'], '/', summary['scheduled'], 'complete', summary['complete'], flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['audit', 'score', 'checks'])
    p.add_argument('--responses', type=Path)
    args = p.parse_args()
    audit() if args.mode == 'audit' else scoring_checks() if args.mode == 'checks' else score(args.responses)
