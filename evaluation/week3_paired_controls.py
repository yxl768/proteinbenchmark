"""CPU experiments on the frozen Week 3 development set and the recorded 9B responses."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from statistics import median

from conformation_grounding.baselines import solve
from conformation_grounding.evaluate import numeric, score
from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256
from conformation_grounding.paper_protocol import unique, verify_plan
from conformation_grounding.prompts import parse_payload
from conformation_grounding.run import extract_json
from conformation_grounding.tool_backend import execute_tool
from conformation_grounding.week3 import audit_requests, input_identity, verify_packet

PLAN = ROOT / 'experiments/paper_core_v2_20261026'
PACKET = ROOT / 'deliverables/week3_development_20261026'
ACCEPTED = ROOT / 'review/week3_20261026'
MODES = ('hf', 'hf_fixed_tools', 'hf_agent')
STATES = ('A', 'B')
OTHER = {'A': 'B', 'B': 'A'}


def read_experiment():
    verify_plan(PLAN)
    spec, requests = verify_packet(PACKET)
    audit = audit_requests(requests)
    if (audit['pairs'], audit['questions'], len(requests)) != (12, 24, 456):
        raise ValueError('Unexpected development cohort')
    plan_hash, packet_hash = sha256(PLAN / 'experiment.lock.json'), sha256(PACKET / 'packet.lock.json')
    manifest = ACCEPTED / 'final_results.manifest.json'
    committed = load(ACCEPTED / 'acceptance.lock.json')['files']
    if (sha256(manifest) != committed[manifest.relative_to(ROOT).as_posix()]
            or load(manifest)['packet_lock_sha256'] != packet_hash or spec['plan_lock_sha256'] != plan_hash):
        raise ValueError('Development packet/acceptance identity mismatch')
    by_id = unique(requests, 'request_id')
    with (PLAN / 'contact_targets_evaluator_only.jsonl').open(encoding='utf-8') as stream:
        targets = unique((t for line in stream if (t := json.loads(line))['request_id'] in by_id), 'request_id')
    if targets.keys() != by_id.keys():
        raise ValueError('Missing evaluator targets')
    units = defaultdict(dict)
    for rid, row in by_id.items():
        fields = ('pool', 'question_id', 'pair_id', 'condition', 'state', 'protocol', 'prompt_sha256')
        if any(row[key] != targets[rid][key] for key in fields):
            raise ValueError('Incorrect evaluator pairing: ' + rid)
        unit = units[row['question_id']]
        key = row['condition'], row['state']
        if key in unit:
            raise ValueError('Duplicate condition/state')
        unit[key] = rid

    runs, hashes = {}, {}
    for mode in MODES:
        directory = ACCEPTED / 'cluster_results/runs/paper_core_v2' / f'week3_qwen35_{mode}_20261026'
        for filename in ('run_config.json', 'completion.json', 'responses.jsonl'):
            path = directory / filename
            if sha256(path) != committed[path.relative_to(ROOT).as_posix()]:
                raise ValueError('Archived run changed: ' + filename)
        config, done = load(directory / 'run_config.json'), load(directory / 'completion.json')
        expected = {rid for rid, row in by_id.items() if row['condition'] in spec['model_runs'][mode]['conditions']}
        records = unique(read_jsonl(directory / 'responses.jsonl'), 'request_id')
        if (config['backend'] != mode or config['pool'] != 'main_development' or not config['is_language_model']
                or config['packet_lock_sha256'] != packet_hash or config['plan_lock_sha256'] != plan_hash
                or not done['completed'] or set(config['selected_request_ids']) != expected or records.keys() != expected
                or done['attempt_records'] != len(expected) or done['responses_sha256'] != sha256(directory / 'responses.jsonl')):
            raise ValueError('Incomplete or mismatched execution: ' + mode)
        for rid, reply in records.items():
            row = by_id[rid]
            if (reply['prompt_sha256'] != row['prompt_sha256'] or
                    reply['cache_identity_sha256'] != input_identity(row['prompt'], config['revision'], mode) or
                    (reply['error'] is None and extract_json(reply['raw_response']) != reply['prediction'])):
                raise ValueError('Recorded input, cache or raw response mismatch: ' + rid)
        hashes[mode], runs[mode] = done['responses_sha256'], records
    return by_id, targets, units, runs, hashes


def semantic(record, target, tolerance):
    prediction = None if record['error'] else record['prediction']
    result = score(prediction, target, tolerance)
    label = None if result['technical_failure'] or result['abstain'] else prediction['answer']
    return label, result['correct']


def pair_groups(units, targets):
    groups = {}
    pairs = defaultdict(Counter)
    for qid, unit in units.items():
        a, b = (targets[unit['coordinates', state]] for state in STATES)
        group = 'changed' if a['answer'] != b['answer'] else 'stable'
        pairs[a['pair_id']][group] += 1
        groups[qid] = group
    if any(counts != {'changed': 1, 'stable': 1} for counts in pairs.values()):
        raise ValueError('Expected one changed and one stable question per protein pair')
    return groups


def transitions(units, groups, targets, records, condition, tolerance):
    summary = defaultdict(Counter)
    for qid, unit in units.items():
        ids = [unit[condition, state] for state in STATES]
        (a, ca), (b, cb) = [semantic(records[rid], targets[rid], tolerance) for rid in ids]
        tally = summary[groups[qid]]
        tally['questions'] += 1
        tally['both_states_correct'] += ca and cb
        tally['two_valid_same'] += a is not None and a == b
        tally['two_valid_changed'] += a is not None and b is not None and a != b
        tally['at_least_one_unavailable'] += a is None or b is None
    return dict(summary)


def bound_distance(record, target, tolerance):
    if semantic(record, target, tolerance)[0] is None:
        return None
    evidence = record['prediction'].get('evidence')
    if not isinstance(evidence, dict) or not numeric(evidence.get('distance_angstrom')):
        return None
    atoms = evidence.get('atom_pair')
    if not isinstance(atoms, list) or len(atoms) != 2 or set(atoms) != set(target['atom_pair']):
        return None
    return evidence['distance_angstrom']


def input_interventions(by_id, units, groups, targets, records, tolerance):
    sensitivity = defaultdict(Counter)
    invariance = {name: Counter() for name in ('se3', 'anonymized', 'renumber')}
    drifts = defaultdict(list)
    for qid, unit in units.items():
        tally = sensitivity[groups[qid]]
        outcomes = []
        for state in STATES:
            rid = unit['coordinates', state]
            a, ca = semantic(records[rid], targets[rid], tolerance)
            swapped, opposite = unit['structure_replaced', state], unit['coordinates', OTHER[state]]
            if (by_id[swapped]['prompt'] != by_id[opposite]['prompt'] or
                    targets[swapped]['answer'] != targets[opposite]['answer']):
                raise ValueError('Replacement must expose and score the opposite conformation')
            b, cb = semantic(records[swapped], targets[swapped], tolerance)
            tally['directed_comparisons'] += 1
            tally['valid_label_flip'] += a is not None and b is not None and a != b
            tally['valid_same_label'] += a is not None and a == b
            tally['unavailable'] += a is None or b is None
            tally['both_presentations_correct'] += ca and cb
            outcomes.append(ca and cb)
            for name, inv in invariance.items():
                transformed = unit[name, state]
                if targets[rid]['answer'] != targets[transformed]['answer']:
                    raise ValueError('Invariant target differs')
                b, cb = semantic(records[transformed], targets[transformed], tolerance)
                inv['comparisons'] += 1
                inv['equal_both_correct'] += a is not None and a == b and ca and cb
                inv['equal_both_wrong'] += a is not None and a == b and not ca and not cb
                inv['different_valid_labels'] += a is not None and b is not None and a != b
                inv['unavailable'] += a is None or b is None
                left = bound_distance(records[rid], targets[rid], tolerance)
                right = bound_distance(records[transformed], targets[transformed], tolerance)
                if left is not None and right is not None:
                    drifts[name].append(abs(left - right))
        tally['questions'] += 1
        tally['correct_in_both_replacement_directions'] += all(outcomes)
    for name, inv in invariance.items():
        values = drifts[name]
        inv.update({'comparable_distance_evidence': len(values),
                    'reported_distance_drift_over_tolerance': sum(d > tolerance + 1e-12 for d in values)})
        inv['median_abs_distance_drift_angstrom'] = median(values) if values else None
    return dict(sensitivity), invariance


def insufficiency(by_id, units, targets, records, tolerance):
    results = {}
    for condition in ('sequence_only', 'missing_atom'):
        counts = Counter()
        for unit in units.values():
            left, right = (unit[condition, state] for state in STATES)
            counts['questions'] += 1
            counts['identical_visible_prompts'] += by_id[left]['prompt'] == by_id[right]['prompt']
            counts['identical_raw_replies'] += (records[left]['error'] is None and records[right]['error'] is None and
                                                records[left]['raw_response'] == records[right]['raw_response'])
            correct = []
            for rid in (left, right):
                if not targets[rid]['expected_abstain'] or targets[rid]['answer'] is not None:
                    raise ValueError('Insufficiency condition has a geometric target')
                prediction = None if records[rid]['error'] else records[rid]['prediction']
                s = score(prediction, targets[rid], tolerance)
                counts['requests'] += 1
                counts['declared_abstentions'] += s['abstain']
                counts['protocol_correct_requests'] += s['correct']
                correct.append(s['correct'])
            counts['both_states_protocol_correct'] += all(correct)
        results[condition] = {**counts, 'geometry_accuracy': None}
    return results


def dual_controls(by_id, units, groups, targets, records, tolerance):
    reverse = {'gained': 'lost', 'lost': 'gained', 'retained': 'retained', 'absent': 'absent'}
    swap = defaultdict(Counter)
    repeated = Counter()
    for qid, unit in units.items():
        results = []
        for condition, order in (('dual', 'AB'), ('dual_swapped', 'BA'), ('identical', 'AA')):
            rid = unit[condition, order]
            data = parse_payload(by_id[rid]['prompt'])
            for display_state, actual_state in zip(STATES, order):
                source = unit['coordinates', actual_state]
                if (data['coordinates_' + display_state] != parse_payload(by_id[source]['prompt'])['coordinates'] or
                        targets[rid]['answer_' + display_state] != targets[source]['answer']):
                    raise ValueError('Two-state input order or ground truth changed')
            pred = records[rid]['prediction'] if not records[rid]['error'] else None
            s = score(pred, targets[rid], tolerance)
            valid = not (s['technical_failure'] or s['abstain'])
            results.append((pred if valid else None, s['correct']))
        (ab, ca), (ba, cb), (aa, cc) = results
        group = swap[groups[qid]]
        group['questions'] += 1
        group['original_order_correct'] += ca
        group['reversed_order_correct'] += cb
        group['both_orders_correct'] += ca and cb
        group['both_labels_and_change_consistent_on_reversal'] += (
            ab is not None and ba is not None and ab['answer_A'] == ba['answer_B'] and
            ab['answer_B'] == ba['answer_A'] and reverse[ab['change']] == ba['change'])
        repeated['questions'] += 1
        repeated['unavailable'] += aa is None
        repeated['reports_stable_category'] += aa is not None and aa['change'] in ('retained', 'absent')
        repeated['reports_change_category'] += aa is not None and aa['change'] in ('gained', 'lost')
        repeated['both_labels_and_category_correct'] += cc
    return {'AB_and_BA_by_original_truth': dict(swap), 'same_A_in_both_positions': repeated}


def cache_intervention(by_id, units, groups, targets, tolerance):
    results = {}
    for policy in ('week3_full_prompt', 'injected_sequence_and_query_only'):
        results[policy] = {}
        for order in ('AB', 'BA'):
            counts = Counter()
            for qid, unit in units.items():
                cache, classified, supported = {}, [], []
                for state in order:
                    rid = unit['coordinates', state]
                    prompt = by_id[rid]['prompt']
                    payload = parse_payload(prompt)
                    key = (input_identity(prompt, None, 'geometry') if policy == 'week3_full_prompt' else
                           (payload['task'], payload['sequence'], tuple(payload['query_atoms']), payload['contact_cutoff_angstrom']))
                    if key in cache:
                        counts['cache_hits'] += 1
                    else:
                        cache[key] = solve(prompt)
                    s = score(cache[key], targets[rid], tolerance)
                    classified.append(s['correct'])
                    supported.append(s['evidence_correct'])
                group = groups[qid]
                counts[group + '_questions'] += 1
                counts[group + '_both_labels_correct'] += all(classified)
                counts[group + '_both_evidence_correct'] += all(supported)
            results[policy][order] = {'cache_hits': 0, **counts}
    return results


def tool_replay(by_id, records):
    count, affected, worst_delta = 0, 0, 0.0
    for rid, record in records.items():
        events = record['usage']['tool_trace']
        if len(events) != record['usage']['tool_calls']:
            raise ValueError('Tool count/trace mismatch')
        affected += bool(events)
        for event in events:
            result = execute_tool(parse_payload(by_id[rid]['prompt']), event['tool'], event['arguments'])
            actual = dict(event['result'])
            if 'distance_angstrom' in result and numeric(result['distance_angstrom']):
                delta = abs(result.pop('distance_angstrom') - actual.pop('distance_angstrom'))
                if not math.isfinite(delta) or delta > 1e-12:
                    raise ValueError('Replayed tool distance differs')
                worst_delta = max(worst_delta, delta)
            if result != actual:
                raise ValueError('Replayed atoms or tool result differ')
            count += 1
    return {'requests': len(records), 'archived_tool_calls': count, 'requests_using_tools': affected,
            'max_replay_distance_error_angstrom': worst_delta if count else None}


def analyze():
    by_id, targets, units, runs, hashes = read_experiment()
    tolerance = load(PLAN / 'protocol.json')['evidence_tolerance_angstrom']
    groups = pair_groups(units, targets)
    reference = Counter()
    for rid, row in by_id.items():
        judgment = score(solve(row['prompt']), targets[rid], tolerance)
        if not judgment['correct'] or (not targets[rid]['expected_abstain'] and not judgment['evidence_correct']):
            raise ValueError('Geometric reference failed at ' + rid)
        reference[row['condition']] += 1
    sensitivity, invariant = input_interventions(by_id, units, groups, targets, runs['hf'], tolerance)
    transitions_per_run = {mode: transitions(units, groups, targets, records, 'coordinates', tolerance)
                           for mode, records in runs.items()}
    transitions_per_run['hf_facts'] = transitions(units, groups, targets, runs['hf'], 'facts', tolerance)
    return {'scope': 'Week 3 frozen development diagnostic; retrospective paired analysis of recorded 9B responses and new deterministic CPU controls',
            'question_counts': dict(Counter(groups.values())), 'protein_pairs': len({t['pair_id'] for t in targets.values()}),
            'new_LM_calls': 0, 'uploaded_bytes': 0, 'tolerance_angstrom': tolerance,
            'plan_lock_sha256': sha256(PLAN / 'experiment.lock.json'), 'packet_lock_sha256': sha256(PACKET / 'packet.lock.json'),
            'archived_9b_responses_sha256': hashes, 'deterministic_correct_requests_by_condition': dict(reference),
            'archived_9b_pair_results': transitions_per_run, 'structure_replacement_same_nominal_state': sensitivity,
            'geometry_preserving_variants': invariant, 'insufficient_inputs': insufficiency(by_id, units, targets, runs['hf'], tolerance),
            'two_state_controls': dual_controls(by_id, units, groups, targets, runs['hf'], tolerance),
            'archived_tools_independent_replay': {mode: tool_replay(by_id, runs[mode]) for mode in MODES[1:]},
            'isolated_cache_intervention': cache_intervention(by_id, units, groups, targets, tolerance),
            'cache_intervention_design': 'Each question and presentation order starts with an empty in-memory geometry-program cache. The faulty key deliberately drops coordinates; no model runtime cache is changed.'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    report = analyze()
    if args.output:
        if args.output.exists() and load(args.output) != report:
            raise ValueError('Preserve the previous result and choose a new output path')
        dump(args.output, report)
    else:
        print(json.dumps(report, indent=2, allow_nan=False))
