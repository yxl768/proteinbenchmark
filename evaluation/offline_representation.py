"""Offline development-only representation probes; no model or data uploads.

prepare freezes the current admitted development cohort and cached features;
encode performs fresh ESM3 component forwards; probes fits group-disjoint heads.
The probes subcommand also works in the small standalone reproduction bundle.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import importlib.metadata
import json
import math
from pathlib import Path
import time

import numpy as np

from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256, stamp, write_jsonl
from conformation_grounding.probe_controls import fit, predict

PLAN = ROOT / 'experiments/paper_core_v2_20261026'
RELEASE = ROOT / 'review/release_completion_20261025/public_exports/filtered_final/payload'
TRACKS = ('esm3', 'dplm2_multimodal', 'dplm2_sequence', 'dplm2_tokenizer', 'sequence', 'distance')
SEEDS = (7, 17, 27)
BOOT_SEED = 20261105


def require(value, message):
    if not value:
        raise ValueError(message)


def verify_files(directory, lock='results.lock.json'):
    record = load(directory / lock)
    for name, digest in record['files'].items():
        require(sha256(directory / name) == digest, 'Changed locked file: ' + str(directory / name))
    return record


def freeze_files(directory, names, filename):
    dump(directory / filename, {'files': {name: sha256(directory / name) for name in sorted(names)}})


def conservative_blocks(rows):
    """Transitive union of homology, dependencies and exact sequence identities."""
    parent = {r['pair_id']: r['pair_id'] for r in rows}

    def find(p):
        while p != parent[p]:
            parent[p] = parent[parent[p]]
            p = parent[p]
        return p

    seen = {}
    for row in sorted(rows, key=lambda r: r['pair_id']):
        keys = [(k, row[k]) for k in ('homology_component_id', 'dependency_group_id')]
        keys += [('sequence', s) for s in row.get('sequence_group_ids', [])]
        for key in keys:
            if key in seen:
                a, b = find(row['pair_id']), find(seen[key])
                parent[max(a, b)] = min(a, b)
            else:
                seen[key] = row['pair_id']
    roots = sorted({find(p) for p in parent})
    return {p: f'block_{roots.index(find(p)) + 1:02d}' for p in parent}


def old_id(qid):
    dataset, q = qid.rsplit('::', 1)
    return dataset + ':' + q


def prepare(output):
    from conformation_grounding.paper_protocol import verify_plan

    require(not output.exists(), 'Use a new experiment directory')
    verify_plan(PLAN)
    admissions = read_jsonl(PLAN / 'admission_index.jsonl')
    dev = sorted((r for r in admissions if r['pool'] == 'main_development'), key=lambda r: r['question_id'])
    heldout = [r for r in admissions if r['pool'].endswith('_heldout')]
    require(len({r['question_id'] for r in dev}) == len(dev), 'Duplicate development questions')
    overlaps = {}
    for key in ('pair_id', 'homology_component_id', 'dependency_group_id'):
        overlaps[key] = len({r[key] for r in dev} & {r[key] for r in heldout})
    overlaps['sequence_group_id'] = len({s for r in dev for s in r['sequence_group_ids']} &
                                       {s for r in heldout for s in r['sequence_group_ids']})
    require(not any(overlaps.values()), 'Development/heldout overlap')
    blocks = conservative_blocks(dev)
    labels = {r['question_id']: r for r in read_jsonl(RELEASE / 'contact/labels.jsonl')}
    manifests = {r['pair_id']: r for r in read_jsonl(RELEASE / 'contact/manifest.jsonl')}
    directories = {'esm3': ROOT / 'experiments/esm3_encoder_probes_dev_v1',
                   'dplm2': ROOT / 'experiments/dplm2_native_probes_dev_v1'}
    cached, source = {}, {}
    for key, directory in directories.items():
        verify_files(directory)
        cached[key] = {r['sample_id']: r for r in read_jsonl(directory / 'features_private.jsonl')}
        source[str(directory.relative_to(ROOT) / 'results.lock.json')] = sha256(directory / 'results.lock.json')
    legacy_manifests = {}
    for dataset in sorted({r['pair_id'].split('::')[0] for r in dev}):
        directory = ROOT / dataset
        lock = load(directory / 'runs/pilot_v1/dataset.lock.json')
        for name, digest in lock['files'].items():
            require(sha256(directory / name) == digest, 'Legacy data checksum mismatch')
        legacy_manifests[dataset] = {r['pair_id']: r for r in read_jsonl(directory / 'data_manifest/pilot_manifest.jsonl')}
        source[(Path(dataset) / 'runs/pilot_v1/dataset.lock.json').as_posix()] = sha256(directory / 'runs/pilot_v1/dataset.lock.json')
    pair_provenance = []
    for pid in sorted(blocks):
        dataset, pair = pid.split('::')
        entry, old = manifests[pid], legacy_manifests[dataset][pair]
        for state in ('A', 'B'):
            raw = entry['raw_states'][state]
            require(raw['sha256'] == old['raw_sha256_' + state], 'Cached/source raw structure mismatch')
            require(raw['label_chain'] == old['metadata_' + state]['label_chain'], 'Cached/source chain mismatch')
            require(sha256(RELEASE / raw['path']) == raw['sha256'], 'Released raw structure changed')
        norm = ROOT / dataset / 'structures/normalized' / (pair + '.json')
        require(sha256(norm) == old['normalized_sha256'], 'Legacy normalized structure changed')
        require(load(norm)['sequence'] == entry['sequence'], 'Cached/source sequence mismatch')
        pair_provenance.append({'pair_id': pid, 'block_id': blocks[pid], 'raw_states': entry['raw_states'],
                                'sequence_sha256': entry['sequence_group_id']})
    arrays = {t: [] for t in TRACKS}
    rows = []
    aa = 'ARNDCQEGHILKMFPSTWYV'
    for admission in dev:
        qid, pid = admission['question_id'], admission['pair_id']
        truth, entry = labels[qid], manifests[pid]
        i, j = truth['positions']
        seq = entry['sequence']
        sequence = np.zeros(64)
        sequence[:3] = [i / len(seq), j / len(seq), (j-i) / len(seq)]
        sequence[3 + aa.index(seq[i-1])] = 1
        sequence[23 + aa.index(seq[j-1])] = 1
        for state in ('A', 'B'):
            sid = old_id(qid) + ':' + state
            e, d = cached['esm3'][sid], cached['dplm2'][sid]
            target = int(truth['contact_' + state])
            require(e['target'] == d['target'] == target and e['change'] == d['change'] == truth['change'], 'Cache label mismatch')
            require(e['pair_id'] == d['pair_id'] == old_id(pid), 'Cache pair mismatch')
            distance = math.dist(*(a['primary_xyz'] for a in truth['atom_witnesses'][state]))
            require(abs(distance - truth['distances'][state]) < 1e-10 and (distance < 8) == bool(target), 'Coordinate/target mismatch')
            geom = np.zeros(64)
            geom[0] = distance
            for track, value in [('esm3', e['features']), ('dplm2_multimodal', d['DPLM2_multimodal']),
                                 ('dplm2_sequence', d['DPLM2_sequence']), ('dplm2_tokenizer', d['DPLM2_native_tokenizer']),
                                 ('sequence', sequence), ('distance', geom)]:
                arrays[track].append(value)
            rows.append({'sample_id': qid + ':' + state, 'question_id': qid, 'pair_id': pid,
                         'homology_component_id': admission['homology_component_id'],
                         'dependency_group_id': admission['dependency_group_id'], 'block_id': blocks[pid],
                         'state': state, 'target': target, 'change': truth['change'], 'positions': truth['positions'],
                         'cached_esm3_tokens': e['query_tokens'], 'legacy_split': e['split']})
    arrays = {key: np.asarray(value, dtype=np.float64) for key, value in arrays.items()}
    require(all(a.shape == (len(rows), 64) and np.isfinite(a).all() for a in arrays.values()), 'Invalid features')
    for key in ('sequence', 'dplm2_sequence'):
        require(np.array_equal(arrays[key][::2], arrays[key][1::2]), 'Sequence control differs between states')
    transforms = []
    for seed in (20261105, 20261106, 20261107):
        rng = np.random.default_rng(seed)
        rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if np.linalg.det(rotation) < 0:
            rotation[:, 0] *= -1
        transforms.append({'seed': seed, 'rotation': rotation.tolist(), 'translation': rng.uniform(-30, 30, 3).tolist()})
    protocol = {'schema': 'offline_representation_dev_v1', 'frozen_at_utc': stamp(), 'pool': 'main_development',
                'experiment_lock_sha256': sha256(PLAN / 'experiment.lock.json'), 'source_result_locks': source,
                'source_code_sha256': {p: sha256(ROOT / p) for p in ('evaluation/offline_representation.py',
                    'conformation_grounding/probe_controls.py', 'conformation_grounding/io.py', 'conformation_grounding/esm_encoder_probe.py')},
                'questions': len(dev), 'pairs': len(blocks), 'blocks': len(set(blocks.values())), 'feature_width': 64,
                'development_heldout_overlap': overlaps, 'formal_heldout_used_in_fitting_or_selection': 0,
                'selection': 'All currently admitted main development questions; no score-based filtering',
                'evaluation': 'Leave one transitive homology/dependency/sequence block out; all A/B units stay together',
                'training': 'Train-only mean/std; equal blocks, then equal pairs, then equal state samples; BCE lr .1 L2 1e-4; 400 fixed steps',
                'heads': {'linear': [7], 'MLP32': list(SEEDS)}, 'tracks': list(TRACKS) + ['esm3_shuffled_labels'],
                'label_shuffle': 'Permute training state labels within each training block; independent deterministic seed per fold/head seed',
                'distance_control': 'Euclidean distance independently calculated from released atom coordinates; near-oracle positive control',
                'cached_features': 'Frozen pretrained encoder features; no legacy fitted heads reused. New heads refitted in each fold.',
                'se3_transforms': transforms, 'bootstrap': {'seed': BOOT_SEED, 'replicates': 5000,
                    'scope': 'Conditional descriptive block bootstrap on fixed out-of-fold predictions; folds share training data; not full CV uncertainty'},
                'interpretation': 'Exploratory development representation diagnostic. Not full ESM3/Prot2Chat QA, not formal heldout performance or LLM training.',
                'uploaded_bytes': 0, 'paid_API_calls': 0, 'GPU_jobs': 0}
    output.mkdir(parents=True)
    dump(output / 'protocol.json', protocol)
    write_jsonl(output / 'samples_private.jsonl', rows)
    write_jsonl(output / 'pair_provenance.jsonl', pair_provenance)
    np.savez_compressed(output / 'features.npz', **arrays)
    freeze_files(output, ['protocol.json', 'samples_private.jsonl', 'pair_provenance.jsonl', 'features.npz'], 'inputs.lock.json')
    print(json.dumps({k: protocol[k] for k in ('questions', 'pairs', 'blocks', 'development_heldout_overlap')}, ensure_ascii=False), flush=True)


def check_code(protocol, names):
    for name in names:
        require(sha256(ROOT / name) == protocol['source_code_sha256'][name], 'Code changed after protocol freeze: ' + name)


def encode(directory):
    import torch
    from esm.models.vqvae import StructureTokenEncoder
    import esm.models.vqvae as vqvae
    from conformation_grounding.esm_encoder_probe import backbone, query_encode

    verify_files(directory, 'inputs.lock.json')
    require(not (directory / 'encoder.lock.json').exists(), 'Encoder run already frozen')
    protocol = load(directory / 'protocol.json')
    check_code(protocol, ['evaluation/offline_representation.py', 'conformation_grounding/esm_encoder_probe.py'])
    rows = read_jsonl(directory / 'samples_private.jsonl')
    original = np.load(directory / 'features.npz')['esm3']
    stage = load(ROOT / 'resources/esm3_encoder/staging.json')
    require(sha256(ROOT / stage['path']) == stage['sha256'], 'Encoder checkpoint changed')
    torch.set_num_threads(4)
    torch.manual_seed(20261008)
    model = StructureTokenEncoder(d_model=1024, n_heads=1, v_heads=128, n_layers=2, d_out=128, n_codes=4096).eval()
    model.load_state_dict(torch.load(ROOT / stage['path'], map_location='cpu', weights_only=True), strict=True)
    model.requires_grad_(False)
    projection = np.random.default_rng(20261008).normal(0, 1/8, (384, 64)).astype(np.float32)
    manifests = {r['pair_id']: r for r in read_jsonl(RELEASE / 'contact/manifest.jsonl')}
    selected = sorted({r['pair_id'] for r in rows})
    transformed = {f'se3_{t["seed"]}': np.zeros_like(original) for t in protocol['se3_transforms']}
    observations = []
    cache_max = 0.0
    full_check = None
    forwards = 0
    started = time.perf_counter()
    for number, pid in enumerate(selected, 1):
        entry = manifests[pid]
        for state in ('A', 'B'):
            indexes = [i for i, r in enumerate(rows) if r['pair_id'] == pid and r['state'] == state]
            queries = sorted({p-1 for i in indexes for p in rows[i]['positions']})
            lookup = {p: i for i, p in enumerate(queries)}
            raw = entry['raw_states'][state]
            require(sha256(RELEASE / raw['path']) == raw['sha256'], 'Raw coordinates changed')
            coords = backbone(RELEASE / raw['path'], raw['label_chain'], len(entry['sequence']))
            require(np.isfinite(coords[queries]).all(), 'Unsupported backbone in frozen development cohort')
            cases = [('original', coords)]
            cases += [(f'se3_{t["seed"]}', (coords @ np.asarray(t['rotation']) + t['translation']).astype(np.float32))
                      for t in protocol['se3_transforms']]
            base_tokens = base_z = None
            for condition, xyz in cases:
                tensor = torch.from_numpy(xyz[None])
                fallback = False
                with torch.inference_mode():
                    try:
                        z, tokens = query_encode(model, tensor, queries)
                    except ValueError as exc:
                        if 'KNN first-node tie' not in str(exc):
                            raise
                        full_z, full_tokens = model.encode(tensor)
                        z, tokens = full_z[0, queries], full_tokens[0, queries]
                        fallback = True
                    forwards += 1
                    if full_check is None:
                        full_z, full_tokens = model.encode(tensor)
                        forwards += 1
                        full_check = {'pair_id': pid, 'state': state, 'tokens_equal': bool(torch.equal(tokens, full_tokens[0, queries])),
                                      'max_abs_error': float((z-full_z[0, queries]).abs().max())}
                        require(full_check['tokens_equal'] and full_check['max_abs_error'] < 1e-5, 'Optimized/full encoder mismatch')
                z, tokens = z.numpy(), tokens.numpy()
                distances = []
                for i in indexes:
                    p, q = [v-1 for v in rows[i]['positions']]
                    a, b = z[lookup[p]], z[lookup[q]]
                    feature = np.concatenate((a, b, np.abs(a-b))) @ projection
                    if condition == 'original':
                        require([int(tokens[lookup[p]]), int(tokens[lookup[q]])] == rows[i]['cached_esm3_tokens'], 'Cached tokens differ from fresh forward')
                        cache_max = max(cache_max, float(np.max(np.abs(feature-original[i]))))
                    else:
                        transformed[condition][i] = feature
                    distance = float(np.linalg.norm(xyz[p, 1].astype(float)-xyz[q, 1].astype(float)))
                    distances.append(abs(distance-float(np.linalg.norm(coords[p, 1].astype(float)-coords[q, 1].astype(float)))))
                    require((distance < 8) == bool(rows[i]['target']), 'SE3 changed geometric target')
                if condition == 'original':
                    base_tokens, base_z = tokens.copy(), z.copy()
                else:
                    observations.append({'pair_id': pid, 'state': state, 'condition': condition, 'query_residues': len(queries),
                        'token_matches': int((tokens == base_tokens).sum()), 'token_mismatches': int((tokens != base_tokens).sum()),
                        'quantized_max_abs_delta': float(np.max(np.abs(z-base_z))),
                        'distance_max_abs_delta_angstrom': max(distances), 'full_forward_fallback': fallback})
        print(f'ESM3 original + 3 SE(3): {number}/{len(selected)} pairs, {time.perf_counter()-started:.1f}s', flush=True)
    require(cache_max < 1e-4, 'Cached feature drift exceeds fixed replay tolerance')
    np.savez_compressed(directory / 'se3_features.npz', **transformed)
    write_jsonl(directory / 'encoder_observations.jsonl', observations)
    summary = {'status': 'completed', 'scope': 'ESM3 StructureTokenEncoder only; 3 proper rotations/translations per real structure',
               'pairs': len(selected), 'structures': 2*len(selected), 'fresh_forward_calls': forwards,
               'cache_samples_verified': len(rows), 'cached_feature_max_abs_delta': cache_max, 'full_forward_check': full_check,
               'query_token_comparisons': sum(r['query_residues'] for r in observations),
               'query_token_matches': sum(r['token_matches'] for r in observations),
               'query_token_mismatches': sum(r['token_mismatches'] for r in observations),
               'transformed_geometry_labels_checked': len(rows)*len(transformed),
               'geometry_max_abs_delta_angstrom': max(r['distance_max_abs_delta_angstrom'] for r in observations),
               'weight_sha256': stage['sha256'], 'vqvae_source_sha256': sha256(vqvae.__file__),
               'torch': torch.__version__, 'numpy': np.__version__, 'esm': importlib.metadata.version('esm'),
               'device': 'cpu', 'threads': 4, 'elapsed_seconds': time.perf_counter()-started,
               'uploaded_bytes': 0, 'formal_heldout_examples': 0}
    dump(directory / 'encoder_summary.json', summary)
    freeze_files(directory, ['se3_features.npz', 'encoder_observations.jsonl', 'encoder_summary.json'], 'encoder.lock.json')
    print(json.dumps(summary, ensure_ascii=False), flush=True)


def pair_values(rows, predictions):
    grouped = defaultdict(dict)
    for r, pred in zip(rows, predictions):
        require(r['state'] not in grouped[r['question_id']], 'Duplicate A/B sample')
        grouped[r['question_id']][r['state']] = (r, bool(pred == r['target']))
    require(len(predictions) == len(rows), 'Prediction length mismatch')
    result = []
    for qid, states in sorted(grouped.items()):
        require(set(states) == {'A', 'B'}, 'Incomplete A/B unit')
        a, b = states['A'], states['B']
        require(all(a[0][k] == b[0][k] for k in ('pair_id', 'block_id', 'change')), 'A/B metadata differ')
        result.append({**a[0], 'correct': float(a[1] and b[1])})
    return result


def block_means(pairs, changed=None):
    per_pair = defaultdict(list)
    for r in pairs:
        if changed is not None and (r['change'] in ('gained', 'lost')) != changed:
            continue
        per_pair[r['block_id'], r['pair_id']].append(r['correct'])
    blocks = defaultdict(list)
    for (bid, _), values in per_pair.items():
        blocks[bid].append(float(np.mean(values)))
    return {k: float(np.mean(v)) for k, v in sorted(blocks.items())}


def interval(values):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(BOOT_SEED)
    boot = values[rng.integers(0, len(values), size=(5000, len(values)))].mean(1)
    return {'mean': float(values.mean()), 'ci95': np.quantile(boot, [.025, .975]).tolist(), 'blocks': len(values)}


def score_rows(rows, prediction):
    pairs = pair_values(rows, prediction)
    return {name: {**interval(list(block_means(pairs, selected).values())),
                    'questions': sum(selected is None or (r['change'] in ('gained', 'lost')) == selected for r in pairs)}
            for name, selected in [('all', None), ('changed', True), ('stable', False)]}


def training_weights(rows):
    groups = defaultdict(set)
    count = Counter(r['pair_id'] for r in rows)
    for r in rows:
        groups[r['block_id']].add(r['pair_id'])
    return np.array([1/len(groups)/len(groups[r['block_id']])/count[r['pair_id']] for r in rows])


def shuffled_labels(rows, labels, seed):
    rng = np.random.default_rng(seed)
    result = labels.copy()
    for block in sorted({r['block_id'] for r in rows}):
        indexes = np.array([i for i, r in enumerate(rows) if r['block_id'] == block])
        result[indexes] = rng.permutation(result[indexes])
    return result


def probes(directory, output):
    verify_files(directory, 'inputs.lock.json')
    verify_files(directory, 'encoder.lock.json')
    protocol = load(directory / 'protocol.json')
    check_code(protocol, ['evaluation/offline_representation.py', 'conformation_grounding/probe_controls.py', 'conformation_grounding/io.py'])
    require(not output.exists(), 'Use a new probe output directory')
    rows = read_jsonl(directory / 'samples_private.jsonl')
    features = dict(np.load(directory / 'features.npz'))
    variants = dict(np.load(directory / 'se3_features.npz'))
    labels = np.asarray([r['target'] for r in rows])
    blocks = sorted({r['block_id'] for r in rows})
    heads = [(0, 7)] + [(32, seed) for seed in SEEDS]
    runs = [(t, hidden, seed) for t in (*TRACKS, 'esm3_shuffled_labels') for hidden, seed in heads]
    predictions = {f'{t}_h{h}_s{s}': np.full(len(rows), -1, dtype=np.int64) for t, h, s in runs}
    invariance = {f'esm3_h{h}_s{s}__{v}': np.full(len(rows), -1, dtype=np.int64) for h, s in heads for v in variants}
    output.mkdir(parents=True)
    (output / 'models').mkdir()
    fold_audit = []
    started = time.perf_counter()
    for fold, block in enumerate(blocks):
        train = np.array([i for i, r in enumerate(rows) if r['block_id'] != block])
        test = np.array([i for i, r in enumerate(rows) if r['block_id'] == block])
        tr, te = [rows[i] for i in train], [rows[i] for i in test]
        overlap = {key: len({r[key] for r in tr} & {r[key] for r in te})
                   for key in ('block_id', 'pair_id', 'homology_component_id', 'dependency_group_id', 'question_id')}
        require(not any(overlap.values()), 'Fold leakage')
        weights = training_weights(tr)
        require(abs(weights.sum()-1) < 1e-12, 'Bad training weights')
        fold_audit.append({'heldout_block': block, 'train_samples': len(train), 'validation_samples': len(test),
                           'train_blocks': sorted({r['block_id'] for r in tr}), 'overlap': overlap,
                           'train_sample_ids': [r['sample_id'] for r in tr], 'validation_sample_ids': [r['sample_id'] for r in te]})
        for track, hidden, seed in runs:
            source = 'esm3' if track == 'esm3_shuffled_labels' else track
            x = features[source][train]
            mean, scale = x.mean(0), x.std(0)
            scale[scale < 1e-8] = 1
            y = labels[train]
            if track == 'esm3_shuffled_labels':
                y = shuffled_labels(tr, y, BOOT_SEED + 1000*fold + seed)
            model = fit((x-mean)/scale, y, weights, seed, hidden=hidden, steps=400, lr=.1)
            tag = f'{track}_h{hidden}_s{seed}'
            predictions[tag][test] = predict((features[source][test]-mean)/scale, model)
            np.savez_compressed(output / 'models' / f'{block}__{tag}.npz', mean=mean, scale=scale, **model)
            if track == 'esm3':
                for name, value in variants.items():
                    invariance[tag + '__' + name][test] = predict((value[test]-mean)/scale, model)
        print(f'Probe fold {fold+1}/{len(blocks)} completed; {time.perf_counter()-started:.1f}s', flush=True)
    require(all(np.isin(p, [0, 1]).all() for p in (*predictions.values(), *invariance.values())), 'Missing out-of-fold prediction')
    metrics = {tag: score_rows(rows, p) for tag, p in predictions.items()}
    aggregate_pairs = {}
    for track in (*TRACKS, 'esm3_shuffled_labels'):
        aggregate_pairs[track + '_linear'] = pair_values(rows, predictions[f'{track}_h0_s7'])
        seed_pairs = [pair_values(rows, predictions[f'{track}_h32_s{seed}']) for seed in SEEDS]
        aggregate_pairs[track + '_MLP32_mean3'] = [{**r, 'correct': float(np.mean([p[i]['correct'] for p in seed_pairs]))}
                                                 for i, r in enumerate(seed_pairs[0])]
    aggregate = {tag: {name: interval(list(block_means(pairs, changed).values()))
                       for name, changed in [('all', None), ('changed', True), ('stable', False)]}
                 for tag, pairs in aggregate_pairs.items()}
    comparisons = []
    for suffix in ('linear', 'MLP32_mean3'):
        for a, b in [('esm3', 'sequence'), ('dplm2_multimodal', 'dplm2_sequence'), ('dplm2_tokenizer', 'dplm2_sequence'),
                     ('esm3', 'esm3_shuffled_labels')]:
            for subset, changed in [('all', None), ('changed', True)]:
                left = block_means(aggregate_pairs[a+'_'+suffix], changed)
                right = block_means(aggregate_pairs[b+'_'+suffix], changed)
                require(left.keys() == right.keys(), 'Comparison group mismatch')
                comparisons.append({'left': a+'_'+suffix, 'right': b+'_'+suffix, 'subset': subset,
                                    **interval([left[k]-right[k] for k in left])})
    se3 = {}
    for key, p in invariance.items():
        original = predictions[key.split('__')[0]]
        se3[key] = {'single_predictions': len(rows), 'same_labels': int((p == original).sum()),
                    'both_correct': int(((p == labels) & (original == labels)).sum()),
                    'both_wrong': int(((p != labels) & (original != labels)).sum()), 'metrics': score_rows(rows, p)}
    erased = {tag: score_rows(rows, np.repeat(p[::2], 2)) for tag, p in predictions.items() if tag.startswith('esm3_h')}
    tokens = np.array([r['cached_esm3_tokens'] for r in rows])
    changed = np.array([r['change'] in ('gained', 'lost') for r in rows[::2]])
    collisions = int(np.all(tokens[::2] == tokens[1::2], axis=1)[changed].sum())
    summary = {'schema': 'offline_group_cv_probe_results_v1', 'created_at_utc': stamp(), 'status': 'completed',
               'input_lock_sha256': sha256(directory / 'inputs.lock.json'), 'encoder_lock_sha256': sha256(directory / 'encoder.lock.json'),
               'scope': protocol['interpretation'], 'questions': len(rows)//2, 'pairs': len({r['pair_id'] for r in rows}),
               'blocks': len(blocks), 'folds': len(blocks), 'fits': len(runs)*len(blocks), 'head_parameters': {'linear': 65, 'MLP32': 2113},
               'metrics_by_run': metrics, 'seed_aggregates': aggregate, 'paired_differences': comparisons,
               'se3_predictions': se3, 'same_A_feature_erasure': erased,
               'esm3_changed_endpoint_token_collisions': {'changed_questions': int(changed.sum()), 'collisions': collisions,
                    'scope': 'Two query endpoints only; no claim of entire protein token collision'},
               'elapsed_seconds': time.perf_counter()-started, 'numpy': np.__version__,
               'formal_heldout_used_in_fitting_or_selection': 0, 'uploaded_bytes': 0, 'GPU_jobs': 0, 'paid_API_calls': 0,
               'confidence_interval_scope': protocol['bootstrap']['scope'], 'no_hyperparameter_or_best_seed_selection': True}
    dump(output / 'summary.json', summary)
    write_jsonl(output / 'fold_audit.jsonl', fold_audit)
    np.savez_compressed(output / 'predictions.npz', **predictions, **invariance)
    with (output / 'metrics.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.writer(stream)
        writer.writerow(['track', 'subset', 'pair_acc_group_macro', 'conditional_CI_low', 'conditional_CI_high', 'blocks'])
        for tag, subsets in aggregate.items():
            for subset, m in subsets.items():
                writer.writerow([tag, subset, m['mean'], *m['ci95'], m['blocks']])
    write_jsonl(output / 'group_scores.jsonl', [{'track': tag, 'subset': subset, 'block_id': block, 'pair_acc': value}
        for tag, pairs in aggregate_pairs.items() for subset, changed_only in [('all', None), ('changed', True), ('stable', False)]
        for block, value in block_means(pairs, changed_only).items()])
    freeze_files(output, [p.relative_to(output).as_posix() for p in output.rglob('*') if p.is_file()], 'results.lock.json')
    print(json.dumps({'fits': summary['fits'], 'seconds': summary['elapsed_seconds'], 'seed_aggregates': aggregate}, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='stage', required=True)
    p = sub.add_parser('prepare')
    p.add_argument('--output', type=Path, required=True)
    p = sub.add_parser('encode')
    p.add_argument('--input', type=Path, required=True)
    p = sub.add_parser('probes')
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.stage == 'prepare':
        prepare(args.output)
    elif args.stage == 'encode':
        encode(args.input)
    else:
        probes(args.input, args.output)


if __name__ == '__main__':
    main()
