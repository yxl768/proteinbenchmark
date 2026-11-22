"""Freeze, run and score CPU representation probes on the full admitted heldout set.

This is a separate full-backbone representation track, not language-model QA.
Heads are trained and locked before any heldout encoder forward is performed.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import time

import numpy as np

from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256, stamp, write_jsonl
from conformation_grounding.probe_controls import fit, predict
from evaluation.offline_representation import (
    PLAN, RELEASE, TRACKS, SEEDS, conservative_blocks, freeze_files, require,
    shuffled_labels, training_weights, verify_files,
)

TRAIN = ROOT / 'experiments/offline_representation_20261105'
CODE = ['evaluation/heldout_representations_20261106.py', 'evaluation/offline_representation.py',
        'conformation_grounding/esm_encoder_probe.py', 'conformation_grounding/dplm_probe.py',
        'conformation_grounding/dplm_backend.py', 'conformation_grounding/dplm_tokenizer.py',
        'conformation_grounding/probe_controls.py', 'conformation_grounding/io.py']
HEADS = [(0, 7)] + [(32, seed) for seed in SEEDS]


def check_code(directory):
    for path, expected in load(directory / 'protocol.json')['code_sha256'].items():
        require(sha256(ROOT / path) == expected, 'Code changed after experiment freeze: ' + path)


def validate_routing(train, test):
    overlaps = {key: len({r[key] for r in train} & {r[key] for r in test})
                for key in ('question_id', 'pair_id', 'homology_component_id', 'dependency_group_id')}
    require(not any(overlaps.values()), 'Development/heldout overlap')
    return overlaps


def prepare(output):
    from conformation_grounding.paper_protocol import verify_plan, digest_text
    from conformation_grounding.prompts import parse_payload

    require(not output.exists(), 'Use a new heldout experiment directory')
    verify_plan(PLAN)
    verify_files(TRAIN, 'inputs.lock.json')
    admissions = read_jsonl(PLAN / 'admission_index.jsonl')
    selected = {r['question_id']: r for r in admissions if r['pool'] == 'main_heldout'}
    require(set(selected) == set(load(PLAN / 'cohorts.json')['main_heldout']['full_question_ids']), 'Heldout cohort mismatch')
    dev = read_jsonl(TRAIN / 'samples_private.jsonl')
    overlaps = validate_routing(dev, list(selected.values()))
    blocks = conservative_blocks(list(selected.values()))
    metadata = {r['pair_id']: r for r in read_jsonl(RELEASE / 'contact/manifest.jsonl')}
    sequence_overlap = {metadata[r['pair_id']]['sequence_group_id'] for r in dev} & {
        metadata[r['pair_id']]['sequence_group_id'] for r in selected.values()}
    require(not sequence_overlap, 'Exact-sequence development/heldout overlap')
    inputs = {}
    with (PLAN / 'contact_requests.jsonl').open(encoding='utf8') as stream:
        for line in stream:
            request = json.loads(line)
            if request['pool'] != 'main_heldout' or request['condition'] != 'coordinates':
                continue
            require(digest_text(request['prompt']) == request['prompt_sha256'], 'Prompt checksum mismatch')
            payload = parse_payload(request['prompt'])
            qid, state = request['question_id'], request['state']
            require(qid in selected and state in ('A', 'B'), 'Unexpected request routing')
            positions = [int(a.split(':')[1]) for a in payload['query_atoms']]
            pid = request['pair_id']
            require(payload['sequence'] == metadata[pid]['sequence'], 'Input sequence differs')
            row = {k: request[k] for k in ('question_id', 'pair_id', 'homology_component_id', 'dependency_group_id',
                                           'state', 'request_id', 'prompt_sha256')}
            row.update(sample_id=qid+':'+state, block_id=blocks[pid], positions=positions,
                       query_coordinates=[payload['coordinates'][a] for a in payload['query_atoms']])
            require((qid, state) not in inputs, 'Duplicate heldout request')
            inputs[qid, state] = row
    require(set(inputs) == {(q, s) for q in selected for s in ('A', 'B')}, 'Incomplete full heldout inputs')
    rows = [inputs[key] for key in sorted(inputs)]
    pairs = []
    for pid in sorted(blocks):
        entry = metadata[pid]
        for raw in entry['raw_states'].values():
            require(sha256(RELEASE / raw['path']) == raw['sha256'], 'Raw structure mismatch')
        pairs.append({k: entry[k] for k in ('pair_id', 'sequence', 'sequence_group_id', 'raw_states')})
    dev_features = dict(np.load(TRAIN / 'features.npz'))
    require(all(x.shape == (len(dev), 64) and np.isfinite(x).all() for x in dev_features.values()), 'Invalid train features')
    protocol = {'schema': 'formal_heldout_representation_v1', 'created_at_utc': stamp(),
        'track': 'full_native_backbone_frozen_representation_plus_small_supervised_probe',
        'source_plan_sha256': sha256(PLAN / 'experiment.lock.json'), 'training_input_lock_sha256': sha256(TRAIN / 'inputs.lock.json'),
        'code_sha256': {p: sha256(ROOT / p) for p in CODE}, 'training_questions': len(dev)//2,
        'training_pairs': len({r['pair_id'] for r in dev}), 'training_groups': len({r['block_id'] for r in dev}),
        'heldout_questions': len(selected), 'heldout_pairs': len(pairs), 'heldout_blocks': len(set(blocks.values())),
        'overlaps': {**overlaps, 'sequence_group_id': len(sequence_overlap)},
        'selection': 'Every question in frozen main_heldout; no outcome-dependent filtering',
        'training': 'Same 64-dimensional frozen projections and train-only scaling as development. Equal blocks, then pairs, then state samples; BCE, 400 steps, lr .1, L2 1e-4.',
        'heads': {'linear': [7], 'MLP32': list(SEEDS)}, 'tracks': list(TRACKS)+['esm3_shuffled_labels'],
        'primary_readout': 'linear fixed before extraction; all three MLP seeds and their mean also reported, no best-seed selection',
        'native_input': 'Full sequence-indexed N/CA/C backbone; ambiguous, missing or non-unit-occupancy residues masked; no imputation, truncation or residue collapse',
        'native_support': 'Both query residues must have valid N/CA/C in BOTH states; unsupported and failures remain incorrect in the full-cohort denominator; also report support-only sensitivity',
        'length': {'maximum_sequence_length': max(len(p['sequence']) for p in pairs),
                   'pairs_above_legacy_1024_CPU_cutoff': sum(len(p['sequence']) > 1024 for p in pairs),
                   'policy': 'Attempt every complete sequence, including the one length-1158 chain; no truncation. Report <=1024 sensitivity separately.'},
        'inference': 'Unmodified pinned pretrained models, CPU float32 eval mode, 4 torch threads, seed 20261008; no sequence generation or language-model QA',
        'bootstrap': '5000 paired conservative-block resamples, seed 20261106; questions averaged within pairs, pairs within blocks, blocks equally weighted',
        'historical_exposure': '9B outputs on this cohort have already been analyzed. This is a new secondary representation protocol, not an untouched preregistered replication of the 9B input track.',
        'uploaded_bytes': 0, 'GPU_jobs': 0, 'paid_API_calls': 0}
    output.mkdir(parents=True)
    dump(output / 'protocol.json', protocol)
    write_jsonl(output / 'heldout_inputs.jsonl', rows)
    write_jsonl(output / 'structure_pairs.jsonl', pairs)
    write_jsonl(output / 'training_samples_private.jsonl', dev)
    np.savez_compressed(output / 'training_features.npz', **dev_features)
    freeze_files(output, ['protocol.json', 'heldout_inputs.jsonl', 'structure_pairs.jsonl',
                         'training_samples_private.jsonl', 'training_features.npz'], 'inputs.lock.json')
    print(json.dumps({k: protocol[k] for k in ('training_questions', 'heldout_questions', 'heldout_pairs', 'heldout_blocks', 'overlaps')}), flush=True)


def train(directory):
    verify_files(directory, 'inputs.lock.json')
    check_code(directory)
    output = directory / 'heads'
    require(not output.exists(), 'Heads already exist; do not refit after heldout extraction')
    require(not any((directory / ('encoding_'+k)).exists() for k in ('esm3', 'dplm2')), 'Cannot train after opening heldout representation track')
    rows = read_jsonl(directory / 'training_samples_private.jsonl')
    features = dict(np.load(directory / 'training_features.npz'))
    labels = np.array([r['target'] for r in rows])
    weights = training_weights(rows)
    output.mkdir()
    records = []
    for track in (*TRACKS, 'esm3_shuffled_labels'):
        source = 'esm3' if track == 'esm3_shuffled_labels' else track
        x = features[source]
        mean, scale = x.mean(0), x.std(0)
        scale[scale < 1e-8] = 1
        for hidden, seed in HEADS:
            y = shuffled_labels(rows, labels, 20261105+seed) if track == 'esm3_shuffled_labels' else labels
            head = fit((x-mean)/scale, y, weights, seed, hidden=hidden, steps=400, lr=.1)
            name = f'{track}_h{hidden}_s{seed}'
            np.savez_compressed(output / (name+'.npz'), mean=mean, scale=scale, **head)
            records.append({'run': name, 'track': track, 'hidden_units': hidden, 'seed': seed})
    dump(output / 'training.json', {'completed_at_utc': stamp(), 'training_examples': len(rows),
         'heldout_examples_used': 0, 'input_lock_sha256': sha256(directory / 'inputs.lock.json'), 'runs': records,
         'numpy': np.__version__})
    freeze_files(output, [p.name for p in output.iterdir() if p.is_file()], 'heads.lock.json')
    print('Frozen', len(records), 'heads; heldout examples used: 0', flush=True)


def pair_key(pid):
    return hashlib.sha256(pid.encode()).hexdigest()[:20]


def backbones(pair):
    from conformation_grounding.esm_encoder_probe import backbone
    result = {}
    for state, raw in pair['raw_states'].items():
        path = RELEASE / raw['path']
        require(sha256(path) == raw['sha256'], 'Structure changed: '+pair['pair_id'])
        result[state] = backbone(path, raw['label_chain'], len(pair['sequence']))
    return result


def support_mask(arrays, rows):
    common = np.isfinite(arrays['A']).all((1, 2)) & np.isfinite(arrays['B']).all((1, 2))
    return np.array([all(common[p-1] for p in row['positions']) for row in rows])


def encode_pair(pair, rows, kind, runtime):
    import torch
    arrays = backbones(pair)
    supported = support_mask(arrays, rows)
    keys = ['esm3'] if kind == 'esm3' else ['dplm2_multimodal', 'dplm2_sequence', 'dplm2_tokenizer']
    values = {k: np.full((len(rows), 64), np.nan, dtype=np.float64) for k in keys}
    query_tokens = np.full((len(rows), 2), -1, dtype=np.int64)
    numeric_delta = 0.
    for index, row in enumerate(rows):
        if not supported[index]:
            continue
        p, q = [v-1 for v in row['positions']]
        coords = arrays[row['state']][[p, q], 1].astype(float)
        error = float(np.max(np.abs(coords-np.asarray(row['query_coordinates']))))
        require(error < 1e-4, 'Backbone query does not match frozen model-visible coordinates')
        numeric_delta = max(numeric_delta, error)
    if not supported.any():
        return values, supported, query_tokens, {'query_CA_max_abs_delta': numeric_delta, 'forward_calls': 0}
    audit = {'query_CA_max_abs_delta': numeric_delta, 'forward_calls': 0}
    model = runtime['model']
    if kind == 'esm3':
        from conformation_grounding.esm_encoder_probe import query_encode
        queries = sorted({p-1 for i, row in enumerate(rows) if supported[i] for p in row['positions']})
        lookup = {p: i for i, p in enumerate(queries)}
        for state in ('A', 'B'):
            tensor = torch.from_numpy(arrays[state][None])
            with torch.inference_mode():
                try:
                    z, tokens = query_encode(model, tensor, queries)
                except ValueError as exc:
                    if 'KNN first-node tie' not in str(exc):
                        raise
                    z, tokens = model.encode(tensor)
                    z, tokens = z[0, queries], tokens[0, queries]
                    audit['full_forward_fallback'] = True
                audit['forward_calls'] += 1
                if runtime['full_check'] is None:
                    full_z, full_tokens = model.encode(tensor)
                    error = float((z-full_z[0, queries]).abs().max())
                    equal = bool(torch.equal(tokens, full_tokens[0, queries]))
                    require(equal and error < 1e-5, 'Official/full ESM3 forward mismatch')
                    runtime['full_check'] = {'pair_id': pair['pair_id'], 'max_abs_error': error, 'tokens_identical': equal}
                    audit['forward_calls'] += 1
            z, tokens = z.numpy(), tokens.numpy()
            for i, row in enumerate(rows):
                if not supported[i] or row['state'] != state:
                    continue
                p, q = [v-1 for v in row['positions']]
                a, b = z[lookup[p]], z[lookup[q]]
                values['esm3'][i] = np.concatenate((a, b, np.abs(a-b))) @ runtime['projection']
                query_tokens[i] = [tokens[lookup[p]], tokens[lookup[q]]]
    else:
        from conformation_grounding.dplm_backend import forward_hidden, sequence_ids
        from conformation_grounding.dplm_probe import native_ids, readout, project_endpoints
        sequence = pair['sequence']
        token_values, hidden_values, token_ids = {}, {}, {}
        for state in ('A', 'B'):
            tokens, mask = runtime['tokenizer'](arrays[state])
            require(np.array_equal(mask.numpy(), np.isfinite(arrays[state]).all((1, 2))), 'Native backbone mask mismatch')
            token_ids[state] = tokens.numpy()
            with torch.inference_mode():
                token_values[state] = runtime['tokenizer'].quantizer.get_codebook_entry(tokens[None])[0].numpy().copy()
                ids = native_ids(sequence, tokens)
                hidden = forward_hidden(model, ids)
                hidden_values[state] = readout(hidden, len(sequence))
                if runtime['full_check'] is None:
                    emb = model.esm.embeddings(ids, attention_mask=ids.ne(model.pad_id))
                    bias = model.esm.get_extended_attention_mask(ids.ne(model.pad_id), ids.shape).repeat(1, model.config.num_attention_heads, ids.shape[1], 1)
                    native = model(input_ids=ids, inputs_embeds=emb, attention_mask=bias, type_ids=ids.lt(33).long())['last_hidden_state']
                    difference = float((native-hidden).abs().max())
                    require(difference < 1e-6, 'Official/full DPLM2 forward mismatch')
                    runtime['full_check'] = {'pair_id': pair['pair_id'], 'max_abs_error': difference}
                    audit['forward_calls'] += 1
                    del native, emb, bias
                del hidden
            audit['forward_calls'] += 2
        with torch.inference_mode():
            seq = readout(forward_hidden(model, sequence_ids(sequence)), len(sequence))
        audit['forward_calls'] += 1
        for i, row in enumerate(rows):
            if not supported[i]:
                continue
            p, q = [v-1 for v in row['positions']]
            s = row['state']
            values['dplm2_multimodal'][i] = project_endpoints(hidden_values[s][p], hidden_values[s][q], runtime['hidden_projection'])
            values['dplm2_sequence'][i] = project_endpoints(seq[p], seq[q], runtime['hidden_projection'])
            values['dplm2_tokenizer'][i] = project_endpoints(token_values[s][p], token_values[s][q], runtime['token_projection'])
            query_tokens[i] = token_ids[s][[p, q]]
    require(all(np.isfinite(v[supported]).all() for v in values.values()), 'Nonfinite native feature')
    return values, supported, query_tokens, audit


def extract(directory, kind):
    import torch
    verify_files(directory, 'inputs.lock.json')
    verify_files(directory / 'heads', 'heads.lock.json')
    check_code(directory)
    output = directory / ('encoding_'+kind)
    if (output / 'results.lock.json').exists():
        verify_files(output)
        print('Already complete:', kind)
        return
    output.mkdir(exist_ok=True)
    (output / 'pairs').mkdir(exist_ok=True)
    torch.set_num_threads(4)
    torch.manual_seed(20261008)
    runtime = {'full_check': None}
    if kind == 'esm3':
        from esm.models.vqvae import StructureTokenEncoder
        stage = load(ROOT / 'resources/esm3_encoder/staging.json')
        require(sha256(ROOT / stage['path']) == stage['sha256'], 'ESM3 checkpoint changed')
        model = StructureTokenEncoder(d_model=1024, n_heads=1, v_heads=128, n_layers=2, d_out=128, n_codes=4096).eval()
        model.load_state_dict(torch.load(ROOT / stage['path'], map_location='cpu', weights_only=True), strict=True)
        model.requires_grad_(False)
        runtime.update(model=model, projection=np.random.default_rng(20261008).normal(0, 1/8, (384, 64)).astype(np.float32))
        identity = stage
    else:
        from conformation_grounding.dplm_tokenizer import NativeDPLMTokenizer
        from conformation_grounding.dplm_backend import load_model
        tokenizer = NativeDPLMTokenizer()
        model, identity = load_model()
        runtime.update(model=model, tokenizer=tokenizer,
            hidden_projection=np.random.default_rng(20261008).normal(0, 1/8, (1920, 64)).astype(np.float32),
            token_projection=np.random.default_rng(20261008).normal(0, 1/8, (39, 64)).astype(np.float32))
        identity = {'model': identity, 'tokenizer': tokenizer.metadata}
    rows = read_jsonl(directory / 'heldout_inputs.jsonl')
    pairs = read_jsonl(directory / 'structure_pairs.jsonl')
    by_pair = defaultdict(list)
    for i, row in enumerate(rows):
        by_pair[row['pair_id']].append((i, row))
    records = []
    started = time.perf_counter()
    dump(output / 'runtime.json', {'started_at_utc': stamp(), 'identity': identity, 'torch': torch.__version__,
         'numpy': np.__version__, 'transformers': importlib.metadata.version('transformers'), 'device': 'cpu', 'dtype': 'float32',
         'heads_lock_sha256': sha256(directory / 'heads/heads.lock.json'), 'inputs_lock_sha256': sha256(directory / 'inputs.lock.json')})
    for number, pair in enumerate(pairs, 1):
        pid = pair['pair_id']
        key = pair_key(pid)
        record_path = output / 'pairs' / (key+'.json')
        feature_path = output / 'pairs' / (key+'.npz')
        indexes, local = zip(*by_pair[pid])
        if record_path.exists():
            record = load(record_path)
            require(record['pair_id'] == pid and record['features_sha256'] == sha256(feature_path), 'Changed resume record')
        else:
            begin = time.perf_counter()
            try:
                values, support, tokens, audit = encode_pair(pair, local, kind, runtime)
                error = None
            except (MemoryError, RuntimeError) as exc:
                keys = ['esm3'] if kind == 'esm3' else ['dplm2_multimodal', 'dplm2_sequence', 'dplm2_tokenizer']
                values = {k: np.full((len(local), 64), np.nan) for k in keys}
                support, tokens, audit = np.zeros(len(local), dtype=bool), np.full((len(local), 2), -1), {}
                error = {'type': type(exc).__name__, 'message': str(exc)}
            temporary = feature_path.with_suffix('.writing.npz')
            np.savez_compressed(temporary, indexes=np.asarray(indexes), support=support, query_tokens=tokens, **values)
            temporary.replace(feature_path)
            record = {'pair_id': pid, 'sequence_length': len(pair['sequence']), 'input_samples': len(local),
                      'supported_samples': int(support.sum()), 'status': 'completed' if error is None else 'technical_failure',
                      'error': error, 'audit': audit, 'elapsed_seconds': time.perf_counter()-begin,
                      'features_sha256': sha256(feature_path)}
            dump(record_path, record)
        records.append(record)
        dump(output / 'progress.json', {'kind': kind, 'pairs_done': number, 'pairs_total': len(pairs),
             'supported_samples': sum(r['supported_samples'] for r in records), 'elapsed_session_seconds': time.perf_counter()-started,
             'technical_failures': sum(r['status'] != 'completed' for r in records)})
        print(f'{kind}: {number}/{len(pairs)} pairs, {record["supported_samples"]}/{len(local)} states, {time.perf_counter()-started:.1f}s', flush=True)
    summary = {'status': 'completed', 'kind': kind, 'pairs': len(pairs), 'samples': len(rows),
               'supported_samples': sum(r['supported_samples'] for r in records),
               'technical_failure_pairs': sum(r['status'] != 'completed' for r in records),
               'full_forward_check': runtime['full_check'], 'CPU_elapsed_session_seconds': time.perf_counter()-started,
               'total_pair_elapsed_seconds': sum(r['elapsed_seconds'] for r in records), 'uploaded_bytes': 0, 'GPU_jobs': 0}
    dump(output / 'summary.json', summary)
    freeze_files(output, [p.relative_to(output).as_posix() for p in output.rglob('*') if p.is_file()], 'results.lock.json')
    print(json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='stage', required=True)
    p = sub.add_parser('prepare')
    p.add_argument('--output', type=Path, required=True)
    p = sub.add_parser('train')
    p.add_argument('--input', type=Path, required=True)
    p = sub.add_parser('extract')
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--kind', choices=['esm3', 'dplm2'], required=True)
    args = parser.parse_args()
    if args.stage == 'prepare':
        prepare(args.output)
    elif args.stage == 'train':
        train(args.input)
    else:
        extract(args.input, args.kind)


if __name__ == '__main__':
    main()
