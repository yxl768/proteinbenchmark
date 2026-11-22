"""Post-hoc distance-direction diagnostic for the archived 9B coordinate run."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

from conformation_grounding.cpu_paper_progress_20261031 import FORMAL, NAME, PLAN
from conformation_grounding.evaluate import score
from conformation_grounding.io import load, read_jsonl, sha256
from conformation_grounding.paper_evaluate import finite_number, group_statistics
from conformation_grounding.paper_protocol import digest_text, unique, verify_plan
from conformation_grounding.prompts import parse_payload
from conformation_grounding.run import extract_json


def state_values(request, target, response):
    if not (digest_text(request['prompt']) == request['prompt_sha256'] == target['prompt_sha256']
            == response['prompt_sha256']):
        raise ValueError('Request, response and target have different prompts')
    payload = parse_payload(request['prompt'])
    atoms = payload['query_atoms']
    truth = math.dist(*(payload['coordinates'][a] for a in atoms))
    if (payload['contact_cutoff_angstrom'] != 8 or atoms != target['atom_pair']
            or not math.isclose(truth, target['distance_angstrom'], rel_tol=0, abs_tol=1e-8)
            or ('contact' if truth < 8 else 'no_contact') != target['answer']):
        raise ValueError('Coordinate geometry differs from frozen target')
    pred = None
    if not response['error']:
        pred = extract_json(response['raw_response'])
        if pred != response['prediction']:
            raise ValueError('Raw text differs from imported prediction')
    scoring = score(pred, target, .5)
    if scoring['technical_failure'] or scoring['abstain']:
        return truth, None, None
    evidence = pred.get('evidence')
    distance = None
    if isinstance(evidence, dict) and evidence.get('atom_pair') in (atoms, atoms[::-1]):
        value = evidence.get('distance_angstrom')
        if finite_number(value) and value >= 0:
            distance = value
    return truth, distance, pred['answer']


def describe_change(a, b):
    true_a, dist_a, answer_a = a
    true_b, dist_b, answer_b = b
    if (true_a < 8) == (true_b < 8):
        raise ValueError('A changed-contact question is required')
    expected = ('contact' if true_a < 8 else 'no_contact', 'contact' if true_b < 8 else 'no_contact')
    direction, threshold_correct = 'unavailable', False
    if dist_a is not None and dist_b is not None:
        if dist_a == dist_b:
            direction = 'tie'
        else:
            direction = 'correct' if (dist_a < dist_b) == (true_a < true_b) else 'reversed'
        threshold_correct = ((dist_a < 8), (dist_b < 8)) == ((true_a < 8), (true_b < 8))
    if answer_a is None or answer_b is None:
        labels = 'unavailable'
    elif answer_a == answer_b:
        labels = 'same'
    else:
        labels = 'correct' if (answer_a, answer_b) == expected else 'reversed'
    return {'true_change': 'gained' if true_b < 8 else 'lost', 'direction': direction, 'labels': labels,
            'direction_correct': direction == 'correct', 'threshold_pair_correct': threshold_correct,
            'label_pair_correct': labels == 'correct'}


def counts(rows):
    directions = Counter(r['direction'] for r in rows)
    labels = Counter(r['labels'] for r in rows)
    return {'questions': len(rows), 'pairs': len({r['pair_id'] for r in rows}),
            'distance_direction': {s: directions[s] for s in ('correct', 'reversed', 'tie', 'unavailable')},
            'original_labels': {s: labels[s] for s in ('correct', 'reversed', 'same', 'unavailable')},
            'reported_distances_classify_both_states_correctly': sum(r['threshold_pair_correct'] for r in rows),
            'direction_correct_but_original_labels_not_both_correct':
                sum(r['direction_correct'] and not r['label_pair_correct'] for r in rows)}


def analyze():
    verify_plan(PLAN)
    run = FORMAL / 'runs' / NAME
    config = load(run / 'run_config.json')
    done = load(run / 'completion.json')
    plan_hash = sha256(PLAN / 'experiment.lock.json')
    if (not done['completed'] or done['config_sha256'] != sha256(run / 'run_config.json')
            or done['responses_sha256'] != sha256(run / 'responses.jsonl') or config['plan_lock_sha256'] != plan_hash
            or config['pool'] != 'main_heldout' or config['cohort'] != 'full' or config['conditions'] != ['coordinates']):
        raise ValueError('Formal run provenance or scope differs')
    responses = unique(read_jsonl(run / 'responses.jsonl'), 'request_id')
    targets = unique([r for r in read_jsonl(PLAN / 'contact_targets_evaluator_only.jsonl')
                      if r['pool'] == 'main_heldout' and r['condition'] == 'coordinates'], 'request_id')
    if (len(targets) != done['attempt_records'] or len(targets) != len(config['selected_request_ids'])
            or targets.keys() != responses.keys() or set(targets) != set(config['selected_request_ids'])):
        raise ValueError('The full frozen response and target cohorts must match')
    question_states = defaultdict(dict)
    metadata = {}
    fields = ('question_id', 'pair_id', 'homology_component_id', 'dependency_group_id')
    with (PLAN / 'contact_requests.jsonl').open(encoding='utf-8') as stream:
        for line in stream:
            request = json.loads(line)
            rid = request['request_id']
            if rid not in responses:
                continue
            target = targets.pop(rid)
            qid, state = target['question_id'], target['state']
            meta = {key: target[key] for key in fields}
            if (state not in ('A', 'B') or state in question_states[qid] or target['protocol'] != 'single'
                    or metadata.setdefault(qid, meta) != meta
                    or any(request[k] != target[k] for k in (*fields, 'protocol', 'state', 'condition', 'pool'))):
                raise ValueError('Invalid evaluation pairing')
            question_states[qid][state] = state_values(request, target, responses[rid])
    if targets or any(set(states) != {'A', 'B'} for states in question_states.values()):
        raise ValueError('Missing frozen request or A/B observation')
    changes = []
    for qid, states in question_states.items():
        a, b = states['A'], states['B']
        if (a[0] < 8) != (b[0] < 8):
            changes.append({**metadata[qid], **describe_change(a, b)})
    if {r['pair_id'] for r in changes} != {r['pair_id'] for r in metadata.values()}:
        raise ValueError('A frozen pair has no changed contact; review block aggregation')
    return {'scope': 'Post-hoc, frozen Qwen3.5-9B heldout local CA coordinates, single-state A/B.',
            'input_plan_sha256': plan_hash, 'model_revision': config['revision'], 'responses_sha256': done['responses_sha256'],
            'requests': len(responses), 'questions': len(metadata), 'true_stable_questions': len(metadata) - len(changes),
            'unit': 'All true contact changes; identical reported distances are ties. Missing, abstaining, malformed or wrong-atom distances do not score. No tuning or new inference.',
            'contact_definition': 'Strictly below 8 Angstrom in each state.',
            'all_contact_changes': counts(changes),
            'by_change': {key: counts([r for r in changes if r['true_change'] == key]) for key in ('gained', 'lost')},
            'group_weighted': {key: group_statistics(changes, key)
                               for key in ('direction_correct', 'threshold_pair_correct', 'label_pair_correct')}}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, help='New file for aggregate results; otherwise print to stdout')
    output = parser.parse_args().output
    result = json.dumps(analyze(), indent=2, allow_nan=False)
    if output is None:
        print(result)
    else:
        with output.open('x', encoding='utf-8') as stream:
            stream.write(result + '\n')
