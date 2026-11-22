"""Empirical label prior for the frozen Week 3 development diagnostic."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random

from conformation_grounding.io import ROOT, load, read_jsonl, sha256
from conformation_grounding.paper_evaluate import summarize
from conformation_grounding.paper_protocol import DEFAULT_OUT, verify_plan
from conformation_grounding.week3 import verify_packet


LABELS = {'absent': ('no_contact', 'no_contact'), 'retained': ('contact', 'contact'),
          'gained': ('no_contact', 'contact'), 'lost': ('contact', 'no_contact')}
SEED = 20261103


def run():
    verify_plan(DEFAULT_OUT)
    packet = ROOT / 'deliverables/week3_development_20261026'
    _, requests = verify_packet(packet)
    by_question = {r['question_id'] for r in requests}
    diagnostics = load(DEFAULT_OUT / 'cohorts.json')['main_development']['diagnostic_question_ids']
    if by_question != set(diagnostics):
        raise ValueError('Development comparison cohort changed')
    held_groups = {r['homology_component_id'] for r in requests}
    fit = [r for r in read_jsonl(DEFAULT_OUT / 'admission_index.jsonl') if r['pool'] == 'main_development'
           and r['homology_component_id'] not in held_groups]
    for field in ('question_id', 'pair_id', 'dependency_group_id'):
        if {r[field] for r in requests} & {r[field] for r in fit}:
            raise ValueError('Fit and diagnostic sets overlap: ' + field)
    if not fit or any(r['label'] not in LABELS for r in fit):
        raise ValueError('No usable development-only contact distribution')
    changes = Counter(r['label'] for r in fit)
    states = Counter(answer for r in fit for answer in LABELS[r['label']])
    rng = random.Random(SEED)
    responses = []
    for row in requests:
        # The response generator receives only the requested single/dual format.
        # Identifiers are attached afterwards for evaluator-side pairing.
        frequencies = states if row['protocol'] == 'single' else changes
        labels = sorted(frequencies)
        label = rng.choices(labels, [frequencies[x] for x in labels], k=1)[0]
        if row['protocol'] == 'single':
            answer = {'answer': label}
        else:
            a, b = LABELS[label]
            answer = {'answer_A': a, 'answer_B': b, 'change': label}
        prediction = {**answer, 'abstain': False, 'evidence': {}, 'confidence': frequencies[label] / sum(frequencies.values())}
        responses.append({'request_id': row['request_id'], 'prompt_sha256': row['prompt_sha256'], 'prediction': prediction})
    selected = {r['request_id'] for r in requests}
    targets = [r for r in read_jsonl(DEFAULT_OUT / 'contact_targets_evaluator_only.jsonl') if r['request_id'] in selected]
    metrics = {}
    for condition in sorted({r['condition'] for r in requests}):
        unit = [r for r in targets if r['condition'] == condition]
        ids = {r['request_id'] for r in unit}
        metrics[condition] = summarize(unit, [r for r in responses if r['request_id'] in ids], True,
                                       diagnostic=condition in {'sequence_only', 'missing_atom'})
    return {'schema': 'empirical_label_frequency_dev_v1', 'comparison_scope': 'development diagnostic only',
            'packet_lock_sha256': sha256(packet / 'packet.lock.json'), 'experiment_lock_sha256': sha256(DEFAULT_OUT / 'experiment.lock.json'),
            'implementation_sha256': sha256(__file__), 'seed': SEED,
            'policy': 'One independent draw per request in frozen packet order. Single-state labels pool A and B, dual requests sample empirical joint labels. No coordinates, sequences or testing labels used for fitting.',
            'fit_questions': len(fit), 'fit_pairs': len({r['pair_id'] for r in fit}),
            'fit_components': sorted({r['homology_component_id'] for r in fit}), 'fit_question_ids': sorted(r['question_id'] for r in fit),
            'single_frequencies': dict(states), 'dual_frequencies': dict(changes), 'evaluation_questions': len(by_question),
            'evaluation_components': sorted(held_groups), 'model_calls': 0, 'attempts': len(responses),
            'metrics': metrics, 'predictions': responses}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True, help='New JSON path')
    destination = parser.parse_args().output
    result = run()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, allow_nan=False, separators=(',', ':'))
        stream.write('\n')
    print(f"{result['fit_questions']} fit questions, {result['attempts']} diagnostic predictions: {destination}")
