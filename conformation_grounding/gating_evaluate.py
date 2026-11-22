"""Numeric gate metrics: failures stay in fixed denominators; tiers stay separate."""
from __future__ import annotations
import argparse
from collections import defaultdict
import math
from .io import ROOT, dump, load, read_jsonl, sha256, stamp, write_jsonl
from .gating import direction, validate_groups


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def group_signature(value):
    validate_groups(value)
    return sorted(tuple(sorted(group)) for group in value)


def score(target, response, tolerance=.5):
    prediction = response.get('prediction') if response else None
    result = {k: target[k] for k in ('request_id','question_id','pair_id','family_component_id','tier','variant','protocol','state','true_change')}
    result.update(technical_failure=response is None or bool(response.get('error')), numeric_correct=False,
                  evidence_correct=False, protocol_correct=False, abstain=False, errors=[], direction_correct=False,
                  self_consistent=False, numeric_fields_valid=False)
    if not isinstance(prediction, dict) or result['technical_failure']:
        return result
    fields = ['distance_angstrom'] if target['protocol'] == 'single' else ['distance_A_angstrom', 'distance_B_angstrom', 'delta_angstrom']
    valid = all(finite(prediction.get(k)) for k in fields)
    if any(prediction.get(k, 0) is not None and finite(prediction.get(k)) and prediction[k] < 0
           for k in fields if k != 'delta_angstrom'):
        valid = False
    abstain = prediction.get('abstain') is True
    result['abstain'] = abstain
    confidence = prediction.get('confidence')
    schema = isinstance(prediction.get('abstain'), bool) and finite(confidence) and 0 <= confidence <= 1
    try:
        groups = group_signature(prediction.get('groups')) == group_signature(target['groups'])
    except (ValueError, TypeError):
        groups = False
    result['numeric_fields_valid'] = valid and not abstain
    if result['numeric_fields_valid']:
        result['errors'] = [abs(prediction[k]-target[k]) for k in fields]
        result['numeric_correct'] = max(result['errors']) <= tolerance
        if target['protocol'] == 'dual':
            result['direction_correct'] = prediction.get('direction') == target['direction']
            result['self_consistent'] = abs(prediction['distance_B_angstrom']-prediction['distance_A_angstrom']-prediction['delta_angstrom']) <= tolerance and prediction.get('direction') == direction(prediction['delta_angstrom'])
            result['numeric_correct'] &= result['direction_correct']
        else:
            result['self_consistent'] = True
    result['evidence_correct'] = result['numeric_correct'] and groups and schema
    if target['expected_abstain']:
        result['protocol_correct'] = schema and groups and abstain and all(k in prediction and prediction[k] is None for k in fields)
    else:
        result['protocol_correct'] = result['evidence_correct']
    return result


def macro(rows, key):
    groups = defaultdict(list)
    for row in rows:
        groups[row['family_component_id']].append(float(row[key]))
    return sum(sum(v)/len(v) for v in groups.values())/len(groups) if groups else None


def aggregate(rows):
    pairs = defaultdict(dict)
    for row in rows:
        pairs[row['question_id']][row['state']] = row
    joint = []
    for states in pairs.values():
        if 'A' in states and 'B' in states:
            a, b = states['A'], states['B']
            joint.append({'family_component_id': a['family_component_id'], 'numeric_pair_correct': a['numeric_correct'] and b['numeric_correct'],
                          'evidence_pair_correct': a['evidence_correct'] and b['evidence_correct'],
                          'true_change': a['true_change']})
    valid = [r for r in rows if r['numeric_fields_valid']]
    for row in valid:
        row['mean_numeric_error'] = sum(row['errors'])/len(row['errors'])
    return {'requests': len(rows), 'families': len({r['family_component_id'] for r in rows}),
            'numeric_accuracy_macro_family': macro(rows, 'numeric_correct'),
            'evidence_accuracy_macro_family': macro(rows, 'evidence_correct'),
            'protocol_accuracy_macro_family': macro(rows, 'protocol_correct'),
            'numeric_pair_accuracy_macro_family': macro(joint, 'numeric_pair_correct'),
            'evidence_pair_accuracy_macro_family': macro(joint, 'evidence_pair_correct'),
            'changed_numeric_pair_accuracy_macro_family': macro([r for r in joint if r['true_change'] != 'stable'], 'numeric_pair_correct'),
            'stable_numeric_pair_accuracy_macro_family': macro([r for r in joint if r['true_change'] == 'stable'], 'numeric_pair_correct'),
            'conditional_numeric_MAE_macro_family': macro(valid, 'mean_numeric_error'),
            'numeric_coverage': len(valid)/len(rows), 'technical_failures': sum(r['technical_failure'] for r in rows),
            'abstentions': sum(r['abstain'] for r in rows)}


def evaluate(directory):
    config = load(directory/'run_config.json')
    lock = load(ROOT/config['request_set'])
    if sha256(ROOT/config['request_set']) != config['request_set_sha256']:
        raise ValueError('Input lock changed')
    target_path = ROOT/lock['targets_path']
    if sha256(target_path) != lock['targets_sha256']:
        raise ValueError('Targets changed')
    targets = {r['request_id']: r for r in read_jsonl(target_path)}
    requests = {r['request_id']: r for r in read_jsonl(ROOT/lock['requests_path'])}
    responses = read_jsonl(directory/'responses.jsonl')
    indexed = {r['request_id']: r for r in responses}
    if len(indexed) != len(responses) or set(indexed)-set(config['selected_request_ids']):
        raise ValueError('Response routing mismatch')
    for rid, row in indexed.items():
        if row['prompt_sha256'] != requests[rid]['prompt_sha256']:
            raise ValueError('Response prompt hash mismatch')
    summary = {'created_at_utc': stamp(), 'scope': 'exploratory_development_only',
               'selected_requests': len(config['selected_request_ids']), 'received_responses': len(responses),
               'responses_sha256': sha256(directory/'responses.jsonl'), 'tolerance_sensitivity': {},
               'model_calls': sum(r.get('usage',{}).get('model_calls',1 if config['backend'] != 'geometry' else 0) for r in responses),
               'tool_calls': sum(r.get('usage',{}).get('tool_calls',0) for r in responses),
               'elapsed_call_seconds': sum(r['elapsed_seconds'] for r in responses),
               'input_tokens': sum(r.get('usage',{}).get('input_tokens',0) for r in responses),
               'output_tokens': sum(r.get('usage',{}).get('output_tokens',0) for r in responses)}
    for tolerance in (.25, .5, 1.):
        scored = [score(targets[rid], indexed.get(rid), tolerance) for rid in config['selected_request_ids']]
        grouped = defaultdict(list)
        for row in scored:
            grouped[row['variant']].append(row)
        summary['tolerance_sensitivity'][str(tolerance)] = {variant: aggregate(rows) for variant, rows in grouped.items()}
        if tolerance == .5:
            tiers = defaultdict(list)
            for row in scored:
                tiers[(row['variant'], row['tier'])].append(row)
            summary['primary_by_tier'] = {variant+' / '+tier: aggregate(rows) for (variant,tier), rows in tiers.items()}
            write_jsonl(directory/'scored.jsonl', scored)
    summary['limitations'] = 'Only two operational family components in this pilot. Numeric MAE is conditional on valid numbers; fixed-denominator accuracy includes failures and abstentions. Supplied-fact/tool success measures assisted performance.'
    dump(directory/'metrics.json', summary)
    print('SCORED', directory.name, len(responses), flush=True)
    return summary


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--run', required=True); args = p.parse_args()
    evaluate(ROOT/'runs/gating_v1'/args.run)
