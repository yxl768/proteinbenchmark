"""Independent saved-head checks and evidence for the heldout representation run."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256, stamp, write_jsonl
from conformation_grounding.paper_evaluate import group_statistics
from evaluation.offline_representation import PLAN, RELEASE, SEEDS, require, verify_files, freeze_files


def raw_support_audit(directory, rows, support):
    from Bio.PDB.MMCIF2Dict import MMCIF2Dict
    from conformation_grounding.geometry import column

    pairs = {p['pair_id']: p for p in read_jsonl(directory / 'structure_pairs.jsonl')}
    affected = defaultdict(set)
    for row, ok in zip(rows, support):
        if not ok:
            affected[row['pair_id']].update(row['positions'])
    observations = []
    for pid, positions in sorted(affected.items()):
        for state, raw in pairs[pid]['raw_states'].items():
            path = RELEASE / raw['path']
            require(sha256(path) == raw['sha256'], 'Changed raw support evidence')
            doc = MMCIF2Dict(str(path))
            n = len(column(doc, '_atom_site.id'))
            fields = [column(doc, '_atom_site.'+k, n) for k in (
                'label_asym_id', 'label_seq_id', 'label_atom_id', 'label_alt_id',
                'pdbx_PDB_model_num', 'occupancy')]
            atoms = defaultdict(list)
            for chain, pos, atom, alt, model, occ in zip(*fields):
                if chain == raw['label_chain'] and pos.isdigit() and int(pos) in positions and atom in ('N', 'CA', 'C') and model == '1':
                    atoms[int(pos)].append({'atom': atom, 'alt': alt, 'occupancy': float(occ)})
            for pos in sorted(positions):
                a = atoms[pos]
                missing = [k for k in ('N', 'CA', 'C') if sum(z['atom'] == k for z in a) != 1]
                partial = [z for z in a if z['alt'] not in ('.', '?') or z['occupancy'] != 1]
                if missing or partial:
                    observations.append({'pair_id': pid, 'state': state, 'position': pos,
                        'missing_or_duplicate_atom_types': missing, 'ambiguous_or_partial_atoms': partial,
                        'raw_sha256': raw['sha256'], 'label_chain': raw['label_chain']})
    failures = defaultdict(list)
    for name in ('esm3', 'dplm2'):
        for path in (directory / ('encoding_'+name) / 'pairs').glob('*.json'):
            record = load(path)
            if record['status'] != 'completed':
                failures[record['pair_id']].append({'encoder': name, 'error': record['error']})
    unsupported = []
    for row, ok in zip(rows[::2], support[::2]):
        if ok:
            continue
        witnesses = [o for o in observations if o['pair_id'] == row['pair_id'] and o['position'] in row['positions']]
        unsupported.append({'question_id': row['question_id'], 'pair_id': row['pair_id'],
                            'positions': row['positions'], 'change': row['change'], 'raw_atom_evidence': witnesses,
                            'encoder_failures': failures[row['pair_id']]})
    return observations, unsupported


def independent_pairs(rows, prediction):
    questions = defaultdict(list)
    for row, pred in zip(rows, prediction):
        questions[row['question_id']].append((row, pred))
    values = []
    for qid in sorted(questions):
        q = questions[qid]
        require(len(q) == 2 and {r['state'] for r, _ in q} == {'A', 'B'}, 'Incomplete pair in independent scorer')
        values.append({**q[0][0], 'correct': float(all(p == r['target'] for r, p in q))})
    return values


def verify_scores(pairs, expected):
    count = 0
    for subset, changed in [('all', None), ('changed', True), ('stable', False)]:
        chosen = [r for r in pairs if changed is None or (r['change'] in ('gained', 'lost')) == changed]
        actual = group_statistics(chosen)
        require(actual['macro_group'] is not None and abs(actual['macro_group']-expected[subset]['mean']) < 1e-12,
                'Independent frozen scoring disagreement')
        count += 1
    return count


def audit(directory, scored, output):
    require(not output.exists(), 'Use a new audit output')
    for folder, lock in [(directory, 'inputs.lock.json'), (directory / 'heads', 'heads.lock.json'), (scored, 'results.lock.json')]:
        verify_files(folder, lock)
    report = load(scored / 'summary.json')
    require(report['kind'] == 'all', 'Audit the complete run, not an intermediate single-encoder score')
    rows = read_jsonl(scored / 'evaluation_rows_private.jsonl')
    training_rows = read_jsonl(directory / 'training_samples_private.jsonl')
    training = dict(np.load(directory / 'training_features.npz'))
    features = dict(np.load(scored / 'features_private.npz'))
    supports = dict(np.load(scored / 'support.npz'))
    predictions = dict(np.load(scored / 'predictions.npz'))
    target_rows = {r['request_id']: r for r in read_jsonl(PLAN / 'contact_targets_evaluator_only.jsonl')}
    for row in rows:
        t = target_rows[row['request_id']]
        require(t['pool'] == 'main_heldout' and t['condition'] == 'coordinates' and row['target'] == int(t['answer'] == 'contact'), 'Independent target check failed')
    require(len(rows) == 4012 and len(training_rows) == 1212, 'Unexpected frozen cohort')
    require(not ({r['question_id'] for r in rows} & {r['question_id'] for r in training_rows}), 'Training leakage')
    values, mean_checks, prediction_checks, score_checks = {}, 0, 0, 0
    for run in load(directory / 'heads/training.json')['runs']:
        tag, track = run['run'], run['track']
        source = 'esm3' if track == 'esm3_shuffled_labels' else track
        head = dict(np.load(directory / 'heads' / (tag+'.npz')))
        mean, scale = training[source].mean(0), training[source].std(0)
        scale[scale < 1e-8] = 1
        require(np.array_equal(mean, head['mean']) and np.array_equal(scale, head['scale']), 'Non-training normalization')
        mean_checks += 2
        support = supports[source]
        x = (features[source][support] - mean) / scale
        if run['hidden_units']:
            x = np.tanh(np.matmul(x, head['w1']) + head['b1'])
        independent = np.full(len(rows), -1, dtype=np.int64)
        independent[support] = (np.matmul(x, head['w2']) + head['b2'] >= 0).astype(np.int64)
        require(np.array_equal(independent, predictions[tag]), 'Independent saved-head prediction disagreement')
        prediction_checks += len(rows)
        values[tag] = independent_pairs(rows, independent)
        score_checks += verify_scores(values[tag], report['metrics_by_run'][tag])
    for tag, expected in report['seed_aggregates'].items():
        if tag.endswith('_linear'):
            pairs = values[tag[:-7]+'_h0_s7']
        else:
            track = tag[:-12]
            parts = [values[f'{track}_h32_s{s}'] for s in SEEDS]
            pairs = [{**r, 'correct': sum(part[i]['correct'] for part in parts)/3} for i, r in enumerate(parts[0])]
        score_checks += verify_scores(pairs, expected)
    support = np.logical_and.reduce(list(supports.values()))
    atoms, unsupported = raw_support_audit(directory, rows, support)
    require(all(q['raw_atom_evidence'] or q['encoder_failures'] for q in unsupported), 'Unexplained unsupported question')
    replacement = {}
    for tag, pred in predictions.items():
        same_state = pred.copy()
        same_state[1::2] = pred[::2]
        changed = [r for r in independent_pairs(rows, same_state) if r['change'] in ('gained', 'lost')]
        require(all(r['correct'] == 0 for r in changed), 'A-to-B replacement changed contact success unexpectedly')
        replacement[tag] = {'changed_questions': len(changed), 'correct': 0, 'macro_group_pair_acc': 0.}
    evidence = []
    for name in ('esm3', 'dplm2'):
        for path in (directory / ('encoding_'+name) / 'pairs').glob('*.json'):
            data = np.load(path.with_suffix('.npz'))
            indexes = data['indexes']
            by_q = defaultdict(list)
            for local, global_index in enumerate(indexes):
                by_q[rows[global_index]['question_id']].append((rows[global_index], local))
            for qid, members in by_q.items():
                (a, i), (b, j) = sorted(members, key=lambda x: x[0]['state'])
                if a['change'] in ('gained', 'lost') and data['support'][i] and np.array_equal(data['query_tokens'][i], data['query_tokens'][j]):
                    evidence.append({'encoder': name, 'question_id': qid, 'pair_id': a['pair_id'],
                                     'positions': a['positions'], 'change': a['change'],
                                     'endpoint_tokens': data['query_tokens'][i].tolist(),
                                     'distance_A': float(np.linalg.norm(np.subtract(*a['query_coordinates']))),
                                     'distance_B': float(np.linalg.norm(np.subtract(*b['query_coordinates'])))})
    output.mkdir(parents=True)
    write_jsonl(output / 'unsupported_questions.jsonl', unsupported)
    dump(output / 'raw_backbone_evidence.json', atoms)
    dump(output / 'endpoint_token_collision_evidence.json', evidence)
    dump(output / 'state_replacement_control.json', replacement)
    summary = {'status': 'passed', 'completed_at_utc': stamp(), 'saved_heads_checked': len(predictions),
               'training_normalization_arrays_checked': mean_checks, 'independent_state_prediction_comparisons': prediction_checks,
               'independent_macro_checks': score_checks, 'frozen_targets_checked': len(rows),
               'unsupported_questions_explained': len(unsupported),
               'unsupported_questions_with_raw_atom_evidence': sum(bool(q['raw_atom_evidence']) for q in unsupported),
               'endpoint_token_collisions': len(evidence), 'state_replacement_controls': len(replacement),
               'score_lock_sha256': sha256(scored / 'results.lock.json'), 'audit_code_sha256': sha256(__file__),
               'heads_refitted': 0, 'new_encoder_forwards': 0, 'GPU_jobs': 0, 'uploaded_bytes': 0}
    dump(output / 'summary.json', summary)
    freeze_files(output, [p.name for p in output.iterdir() if p.is_file()], 'results.lock.json')
    print(summary, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--scored', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    audit(args.input, args.scored, args.output)
