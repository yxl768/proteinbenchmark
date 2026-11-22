"""Score sealed representation probes; heldout targets enter only this evaluator."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path

import numpy as np

from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256, stamp, write_jsonl
from conformation_grounding.paper_evaluate import group_statistics
from conformation_grounding.paper_protocol import verify_plan
from conformation_grounding.probe_controls import predict
from evaluation.offline_representation import PLAN, TRACKS, SEEDS, block_means, pair_values, freeze_files, require, verify_files


def bootstrap(values):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return {'mean': None, 'ci95': None, 'blocks': 0}
    rng = np.random.default_rng(20261106)
    draws = values[rng.integers(0, len(values), size=(5000, len(values)))].mean(1)
    return {'mean': float(values.mean()), 'ci95': np.quantile(draws, [.025, .975]).tolist(), 'blocks': len(values)}


def summarize_pairs(pairs):
    results = {}
    for name, changed in [('all', None), ('changed', True), ('stable', False)]:
        selected = [r for r in pairs if changed is None or (r['change'] in ('gained', 'lost')) == changed]
        metrics = bootstrap(list(block_means(selected).values()))
        independent = group_statistics(selected)
        require(not selected or abs(metrics['mean']-independent['macro_group']) < 1e-12, 'Frozen evaluator macro differs')
        results[name] = {**metrics, 'questions': len(selected), 'pairs': len({r['pair_id'] for r in selected}),
                         'micro': float(np.mean([r['correct'] for r in selected])) if selected else None}
    return results


def load_native(directory, kind, rows):
    source = directory / ('encoding_'+kind)
    verify_files(source)
    runtime = load(source / 'runtime.json')
    require(runtime['heads_lock_sha256'] == sha256(directory / 'heads/heads.lock.json'), 'Encoder used different heads')
    require(runtime['inputs_lock_sha256'] == sha256(directory / 'inputs.lock.json'), 'Encoder used different inputs')
    keys = ['esm3'] if kind == 'esm3' else ['dplm2_multimodal', 'dplm2_sequence', 'dplm2_tokenizer']
    features = {k: np.full((len(rows), 64), np.nan) for k in keys}
    supported = np.zeros(len(rows), dtype=bool)
    visited = np.zeros(len(rows), dtype=bool)
    tokens = np.full((len(rows), 2), -1, dtype=np.int64)
    for record_file in sorted((source / 'pairs').glob('*.json')):
        record = load(record_file)
        data_path = record_file.with_suffix('.npz')
        require(sha256(data_path) == record['features_sha256'], 'Pair feature checksum mismatch')
        data = np.load(data_path)
        indexes = data['indexes']
        require(not visited[indexes].any(), 'Duplicated encoded row')
        require(all(rows[i]['pair_id'] == record['pair_id'] for i in indexes), 'Encoded pair alignment mismatch')
        visited[indexes] = True
        supported[indexes] = data['support']
        tokens[indexes] = data['query_tokens']
        for key in keys:
            features[key][indexes] = data[key]
    require(visited.all(), 'Unattempted heldout inputs')
    require(np.array_equal(supported[::2], supported[1::2]), 'A/B support mismatch')
    require(all(np.isfinite(x[supported]).all() for x in features.values()), 'Nonfinite supported features')
    return features, supported, tokens


def score(directory, output, kind):
    require(not output.exists(), 'Use a new scoring output; preserve previous reports')
    verify_plan(PLAN)
    verify_files(directory, 'inputs.lock.json')
    verify_files(directory / 'heads', 'heads.lock.json')
    protocol = load(directory / 'protocol.json')
    require(protocol['source_plan_sha256'] == sha256(PLAN / 'experiment.lock.json'), 'Source evaluation plan differs')
    rows = read_jsonl(directory / 'heldout_inputs.jsonl')
    targets = {r['request_id']: r for r in read_jsonl(PLAN / 'contact_targets_evaluator_only.jsonl')
               if r['pool'] == 'main_heldout' and r['condition'] == 'coordinates'}
    require(set(targets) == {r['request_id'] for r in rows}, 'Frozen heldout target cohort differs')
    sequences = {r['pair_id']: r['sequence'] for r in read_jsonl(directory / 'structure_pairs.jsonl')}
    states = {}
    for row in rows:
        target = targets[row['request_id']]
        require(all(row[k] == target[k] for k in ('question_id', 'pair_id', 'state', 'prompt_sha256')), 'Target join differs')
        row['target'] = int(target['answer'] == 'contact')
        require(target['answer'] in ('contact', 'no_contact') and not target['expected_abstain'], 'Unexpected target')
        states.setdefault(row['question_id'], {})[row['state']] = row['target']
    for row in rows:
        labels = states[row['question_id']]
        require(set(labels) == {'A', 'B'}, 'Incomplete evaluator pair')
        row['change'] = {(0, 1): 'gained', (1, 0): 'lost', (1, 1): 'retained', (0, 0): 'absent'}[labels['A'], labels['B']]
    features, supports, token_values = {}, {}, {}
    kinds = ('esm3', 'dplm2') if kind == 'all' else (kind,)
    for name in kinds:
        values, support, tokens = load_native(directory, name, rows)
        features.update(values)
        supports.update({key: support for key in values})
        token_values[name] = tokens
    aa = 'ARNDCQEGHILKMFPSTWYV'
    features['sequence'], features['distance'] = np.zeros((len(rows), 64)), np.zeros((len(rows), 64))
    for index, row in enumerate(rows):
        seq = sequences[row['pair_id']]
        p, q = row['positions']
        features['sequence'][index, :3] = [p/len(seq), q/len(seq), (q-p)/len(seq)]
        features['sequence'][index, 3+aa.index(seq[p-1])] = 1
        features['sequence'][index, 23+aa.index(seq[q-1])] = 1
        distance = math.dist(*row['query_coordinates'])
        require(abs(distance-targets[row['request_id']]['distance_angstrom']) < 1e-9, 'Distance truth mismatch')
        features['distance'][index, 0] = distance
    supports.update(sequence=np.ones(len(rows), dtype=bool), distance=np.ones(len(rows), dtype=bool))
    training = load(directory / 'heads/training.json')
    require(training['input_lock_sha256'] == sha256(directory / 'inputs.lock.json'), 'Training inputs differ')
    predictions, metrics, aggregate_pairs, coverage = {}, {}, {}, {}
    for run in training['runs']:
        track, tag = run['track'], run['run']
        source = 'esm3' if track == 'esm3_shuffled_labels' else track
        if source not in features:
            continue
        supported = supports[source]
        head = dict(np.load(directory / 'heads' / (tag+'.npz')))
        pred = np.full(len(rows), -1, dtype=np.int64)
        pred[supported] = predict((features[source][supported]-head['mean'])/head['scale'], head)
        predictions[tag] = pred
        pairs = pair_values(rows, pred)
        metrics[tag] = summarize_pairs(pairs)
        coverage[track] = {'scheduled_states': len(rows), 'supported_states': int(supported.sum()),
                           'unsupported_or_failed_states': int((~supported).sum()),
                           'supported_questions': int(supported[::2].sum())}
    tracks = [t for t in (*TRACKS, 'esm3_shuffled_labels') if f'{t}_h0_s7' in predictions]
    for track in tracks:
        aggregate_pairs[track+'_linear'] = pair_values(rows, predictions[f'{track}_h0_s7'])
        seeds = [pair_values(rows, predictions[f'{track}_h32_s{s}']) for s in SEEDS]
        aggregate_pairs[track+'_MLP32_mean3'] = [{**r, 'correct': float(np.mean([p[i]['correct'] for p in seeds]))}
                                               for i, r in enumerate(seeds[0])]
    aggregates = {tag: summarize_pairs(pairs) for tag, pairs in aggregate_pairs.items()}
    common_support = np.logical_and.reduce([supports[key] for key in features])
    common_qids = {row['question_id'] for i, row in enumerate(rows) if common_support[i]}
    support_sensitivity = {tag: summarize_pairs([r for r in pairs if r['question_id'] in common_qids])
                           for tag, pairs in aggregate_pairs.items()}
    short_sensitivity = {tag: summarize_pairs([r for r in pairs if len(sequences[r['pair_id']]) <= 1024])
                         for tag, pairs in aggregate_pairs.items()}
    differences = []
    for suffix in ('linear', 'MLP32_mean3'):
        for left, right in [('esm3', 'sequence'), ('esm3', 'esm3_shuffled_labels'),
                            ('dplm2_multimodal', 'dplm2_sequence'), ('dplm2_tokenizer', 'dplm2_sequence')]:
            a, b = left+'_'+suffix, right+'_'+suffix
            if a not in aggregate_pairs or b not in aggregate_pairs:
                continue
            for subset, changed in [('all', None), ('changed', True)]:
                l, r = block_means(aggregate_pairs[a], changed), block_means(aggregate_pairs[b], changed)
                require(l.keys() == r.keys(), 'Paired comparison block mismatch')
                differences.append({'left': a, 'right': b, 'subset': subset, **bootstrap([l[k]-r[k] for k in l])})
    collisions = {}
    for name, tokens in token_values.items():
        support = supports['esm3' if name == 'esm3' else 'dplm2_multimodal'][::2]
        changed = np.array([r['change'] in ('gained', 'lost') for r in rows[::2]])
        collided = np.all(tokens[::2] == tokens[1::2], axis=1)
        collisions[name] = {'supported_changed_questions': int((support & changed).sum()),
                            'both_endpoint_tokens_identical': int((support & changed & collided).sum())}
    summary = {'schema': 'heldout_representation_scores_v1', 'completed_at_utc': stamp(), 'status': 'completed', 'kind': kind,
               'scope': protocol['track'], 'language_model_QA_responses': 0, 'native_QA_accuracy': None,
               'heldout_questions': len(rows)//2, 'heldout_pairs': len(sequences), 'heldout_blocks': len({r['block_id'] for r in rows}),
               'training_questions': protocol['training_questions'], 'training_pairs': protocol['training_pairs'],
               'heads_frozen_at_utc': training['completed_at_utc'], 'heldout_examples_used_for_fitting_or_tuning': 0,
               'input_lock_sha256': sha256(directory / 'inputs.lock.json'), 'heads_lock_sha256': sha256(directory / 'heads/heads.lock.json'),
               'encoder_result_locks': {k: sha256(directory / ('encoding_'+k) / 'results.lock.json') for k in kinds},
               'evaluation_code_sha256': sha256(__file__), 'coverage': coverage, 'metrics_by_run': metrics,
               'seed_aggregates': aggregates, 'paired_differences': differences,
               'common_support_questions': len(common_qids), 'common_support_sensitivity': support_sensitivity,
               'length_at_most_1024_sensitivity': short_sensitivity, 'endpoint_token_collisions': collisions,
               'true_change_counts': dict(Counter(r['change'] for r in rows[::2])), 'statistical_rule': protocol['bootstrap'],
               'limitations': ['Full native backbone input differs from 9B local CA text; do not rank these as identical-input QA systems.',
                              'Frozen representation plus a supervised small probe, not full ESM3 language reasoning, Prot2Chat QA or DPLM generation.',
                              'All unsupported/technical-failure cases remain incorrect in full-cohort results; supported-only tables are sensitivity analyses.',
                              protocol['historical_exposure']], 'uploaded_bytes': 0, 'GPU_jobs': 0, 'paid_API_calls': 0}
    output.mkdir(parents=True)
    dump(output / 'summary.json', summary)
    write_jsonl(output / 'evaluation_rows_private.jsonl', rows)
    np.savez_compressed(output / 'predictions.npz', **predictions)
    np.savez_compressed(output / 'features_private.npz', **features)
    np.savez_compressed(output / 'support.npz', **supports)
    write_jsonl(output / 'group_scores.jsonl', [{'track': tag, 'subset': subset, 'block_id': bid, 'pair_acc': value}
        for tag, pairs in aggregate_pairs.items() for subset, changed in [('all', None), ('changed', True), ('stable', False)]
        for bid, value in block_means(pairs, changed).items()])
    with (output / 'metrics.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['track', 'subset', 'questions', 'pairs', 'groups', 'pair_acc_macro_group', 'ci_low', 'ci_high'])
        for tag, subsets in aggregates.items():
            for subset, m in subsets.items():
                writer.writerow([tag, subset, m['questions'], m['pairs'], m['blocks'], m['mean'], *m['ci95']])
    freeze_files(output, [p.name for p in output.iterdir() if p.is_file()], 'results.lock.json')
    print(json.dumps({'kind': kind, 'questions': len(rows)//2, 'coverage': coverage,
                      'linear': {t: aggregates[t+'_linear'] for t in tracks}}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--kind', choices=['esm3', 'dplm2', 'all'], default='all')
    args = parser.parse_args()
    score(args.input, args.output, args.kind)
