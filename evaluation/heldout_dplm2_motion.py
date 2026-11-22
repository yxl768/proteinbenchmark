"""Apply the archived ESM3 rigid motion to the frozen DPLM2 heldout inputs."""
import argparse
from collections import defaultdict
from pathlib import Path
import time

import numpy as np

from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256, stamp
from conformation_grounding.probe_controls import predict
from evaluation.heldout_representations_20261106 import backbones, pair_key, support_mask
from evaluation.offline_representation import require, verify_files, freeze_files


BASE = ROOT / 'experiments/heldout_representations_20261106'
DEFAULT = ROOT / 'experiments/local_followup_20261107/dplm2_se3'
TRACKS = ('dplm2_tokenizer', 'dplm2_multimodal')


def encode_motion(pair, rows, original, rotation, translation, tokenizer, model, projections):
    import torch
    from conformation_grounding.dplm_backend import forward_hidden
    from conformation_grounding.dplm_probe import native_ids, project_endpoints, readout

    arrays = backbones(pair)
    support = support_mask(arrays, rows)
    require(np.array_equal(support, original['support']), 'Original support differs')
    values = {track: np.full((len(rows), 64), np.nan) for track in TRACKS}
    tokens_out = np.full((len(rows), 2), -1, dtype=np.int64)
    max_drift, geometry_changes, forwards = 0., 0, 0
    for i, row in enumerate(rows):
        points = np.asarray(row['query_coordinates'])
        moved_points = (points @ rotation.T + translation).astype(np.float32).astype(float)
        d0, d1 = (float(np.linalg.norm(x[0] - x[1])) for x in (points, moved_points))
        max_drift = max(max_drift, abs(d0 - d1))
        geometry_changes += int((d0 < 8.) != (d1 < 8.))
        if support[i]:
            p, q = np.asarray(row['positions']) - 1
            require(np.allclose(arrays[row['state']][[p, q], 1], points, rtol=0, atol=1e-4), 'Wrong query coordinates')
    for state, array in arrays.items():
        if not support.any():
            continue
        moved = (array.astype(float) @ rotation.T + translation).astype(np.float32)
        require(np.array_equal(np.isfinite(moved).all((1, 2)), np.isfinite(array).all((1, 2))), 'Mask changed')
        tokens, mask = tokenizer(moved)
        require(np.array_equal(mask.numpy(), np.isfinite(array).all((1, 2))), 'Tokenizer mask differs')
        with torch.inference_mode():
            vectors = tokenizer.quantizer.get_codebook_entry(tokens[None])[0].numpy()
            hidden = readout(forward_hidden(model, native_ids(pair['sequence'], tokens)), len(array))
        forwards += 2
        for i, row in enumerate(rows):
            if row['state'] != state or not support[i]:
                continue
            p, q = np.asarray(row['positions']) - 1
            tokens_out[i] = tokens.numpy()[[p, q]]
            for track, matrix in zip(TRACKS, (vectors, hidden)):
                values[track][i] = project_endpoints(matrix[p], matrix[q], projections[track])
    require(all(np.isfinite(v[support]).all() for v in values.values()), 'Nonfinite feature')
    return dict(**values, query_tokens=tokens_out, support=support), dict(
        max_geometry_drift=max_drift, geometry_label_changes=geometry_changes, forwards=forwards)


def run(output):
    import torch
    from conformation_grounding.dplm_backend import load_model
    from conformation_grounding.dplm_tokenizer import NativeDPLMTokenizer

    inputs, baseline, heads = BASE / 'inputs.lock.json', BASE / 'encoding_dplm2', BASE / 'heads'
    verify_files(BASE, inputs.name)
    verify_files(baseline)
    verify_files(heads, 'heads.lock.json')
    motion = BASE / 'encoding_esm3_se3'
    verify_files(motion)
    transform = load(motion / 'protocol.json')
    rotation, translation = np.array(transform['rotation']), np.array(transform['translation_angstrom'])
    require(np.allclose(rotation.T @ rotation, np.eye(3)) and abs(np.linalg.det(rotation)-1) < 1e-12, 'Improper rotation')
    spec = {'inputs': sha256(inputs), 'original_encoding': sha256(baseline / 'results.lock.json'),
            'motion': sha256(motion / 'protocol.json'), 'heads': sha256(heads / 'heads.lock.json'),
            'code': sha256(__file__), 'cohort': 'all locked main heldout pairs and questions',
            'rotation': rotation.tolist(), 'translation_angstrom': translation.tolist(),
            'comparison': 'Support, unique endpoint tokens, and all eight already fitted structure-dependent binary heads. One post-hoc rigid motion. No refits.'}
    if (output / 'protocol.json').exists():
        require(load(output / 'protocol.json')['spec'] == spec, 'Changed inputs or code on resume')
    else:
        dump(output / 'protocol.json', {'frozen_at_utc': stamp(), 'spec': spec})
    if (output / 'results.lock.json').exists():
        verify_files(output)
        return
    started = time.perf_counter()
    torch.set_num_threads(4)
    torch.manual_seed(20261008)
    tokenizer = NativeDPLMTokenizer()
    model, identity = load_model()
    prior = load(baseline / 'runtime.json')['identity']
    require(identity == prior['model'] and tokenizer.metadata == prior['tokenizer'], 'Weights differ from baseline')
    projections = {track: np.random.default_rng(20261008).normal(0, 1/8, (dim, 64)).astype(np.float32)
                   for track, dim in zip(TRACKS, (39, 1920))}
    rows = read_jsonl(BASE / 'heldout_inputs.jsonl')
    pairs = read_jsonl(BASE / 'structure_pairs.jsonl')
    by_pair = defaultdict(list)
    for i, row in enumerate(rows):
        by_pair[row['pair_id']].append(i)
    directory = output / 'pairs'
    directory.mkdir(exist_ok=True)
    comparisons = {}
    head_weights = {}
    for head in load(heads / 'training.json')['runs']:
        if head['track'] in TRACKS:
            tag = head['run']
            head_weights[tag] = (head['track'], dict(np.load(heads / (tag + '.npz'))))
            comparisons[tag] = {'states': 0, 'changed': 0}
    endpoints, mismatches, changed_decisions = {}, [], []
    count, forwards, label_changes, max_drift = 0, 0, 0, 0.
    for n, pair in enumerate(pairs, 1):
        pid = pair['pair_id']
        indexes = by_pair[pid]
        local = [rows[i] for i in indexes]
        key = pair_key(pid)
        result, receipt = directory / (key+'.npz'), directory / (key+'.json')
        with np.load(baseline / 'pairs' / (key+'.npz')) as original:
            require(np.array_equal(original['indexes'], indexes), 'Original routing differs')
            if receipt.exists():
                audit = load(receipt)
                require(audit['id'] == pid and audit['sha256'] == sha256(result), 'Changed pair result')
            else:
                values, audit = encode_motion(pair, local, original, rotation, translation, tokenizer, model, projections)
                tmp = result.with_suffix('.tmp.npz')
                np.savez_compressed(tmp, **values, indexes=indexes)
                tmp.replace(result)
                audit.update(id=pid, sha256=sha256(result))
                dump(receipt, audit)
            with np.load(result) as moved:
                valid = moved['support']
                require(np.array_equal(valid, original['support']) and np.array_equal(moved['indexes'], indexes), 'Bad comparison alignment')
                count += int(valid.sum())
                for i in np.flatnonzero(valid):
                    for pos, a, b in zip(local[i]['positions'], original['query_tokens'][i], moved['query_tokens'][i]):
                        unit = (pid, local[i]['state'], pos)
                        require(endpoints.setdefault(unit, (int(a), int(b))) == (a, b), 'Inconsistent repeated residue')
                for tag, (track, head) in head_weights.items():
                    before, after = (predict((data[track][valid]-head['mean'])/head['scale'], head) for data in (original, moved))
                    comparisons[tag]['states'] += len(before)
                    comparisons[tag]['changed'] += int((before != after).sum())
                    for j in np.flatnonzero(before != after):
                        changed_decisions.append({'head': tag, 'request_id': local[np.flatnonzero(valid)[j]]['request_id'],
                                                  'before': int(before[j]), 'after': int(after[j])})
        forwards += audit['forwards']
        label_changes += audit['geometry_label_changes']
        max_drift = max(max_drift, audit['max_geometry_drift'])
        if n % 10 == 0 or n == len(pairs):
            print(f'{n}/{len(pairs)} pairs, {time.perf_counter()-started:.1f}s', flush=True)
    for (pid, state, pos), (before, after) in endpoints.items():
        if before != after:
            mismatches.append(dict(pair_id=pid, state=state, position=pos, before=before, after=after))
    require(label_changes == 0 and count == load(baseline / 'summary.json')['supported_samples'], 'Geometry or coverage changed')
    dump(output / 'mismatches.json', {'unique_tokens': mismatches, 'state_predictions': changed_decisions})
    dump(output / 'summary.json', {'pairs': len(pairs), 'questions': len(rows)//2, 'geometry_states': len(rows),
         'supported_states': count, 'unique_endpoint_tokens': len(endpoints), 'changed_endpoint_tokens': len(mismatches),
         'predictions_by_head': comparisons, 'prediction_comparisons': sum(v['states'] for v in comparisons.values()),
         'changed_predictions': len(changed_decisions), 'geometry_labels_changed': label_changes, 'max_distance_drift_angstrom': max_drift,
         'tokenizer_plus_multimodal_forwards': forwards, 'current_session_wall_seconds': time.perf_counter()-started,
         'GPU_hours': 0, 'upload_bytes': 0, 'paid_API_calls': 0})
    freeze_files(output, [p.relative_to(output).as_posix() for p in output.rglob('*') if p.is_file()], 'results.lock.json')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT)
    run(parser.parse_args().output)
