"""One fixed, post-hoc SE(3) robustness diagnostic; primary heads stay locked."""
from __future__ import annotations

from collections import defaultdict
import time

import numpy as np

from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256, stamp
from conformation_grounding.probe_controls import predict
from evaluation.heldout_representations_20261106 import backbones, pair_key
from evaluation.offline_representation import require, verify_files, freeze_files

BASE = ROOT / 'experiments/heldout_representations_20261106'
OUT = BASE / 'encoding_esm3_se3'


def main():
    import torch
    from esm.models.vqvae import StructureTokenEncoder
    from conformation_grounding.esm_encoder_probe import query_encode

    verify_files(BASE, 'inputs.lock.json')
    verify_files(BASE / 'heads', 'heads.lock.json')
    verify_files(BASE / 'encoding_esm3')
    require(not OUT.exists(), 'Preserve previous robustness run')
    stage = load(ROOT / 'resources/esm3_encoder/staging.json')
    require(sha256(ROOT / stage['path']) == stage['sha256'], 'Changed ESM3 weights')
    OUT.mkdir()
    rng = np.random.default_rng(20261106)
    rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(rotation) < 0:
        rotation[:, -1] *= -1
    translation = rng.uniform(-30, 30, 3)
    require(np.allclose(rotation.T @ rotation, np.eye(3)) and abs(np.linalg.det(rotation)-1) < 1e-12,
            'Transform must be a proper rotation')
    dump(OUT / 'protocol.json', {'frozen_at_utc': stamp(), 'seed': 20261106,
         'rotation': rotation.tolist(), 'translation_angstrom': translation.tolist(),
         'cohort': 'all 223 main-heldout pairs, every question retained',
         'status': 'post-hoc robustness diagnostic after primary ESM3 results; no tuning or primary-score change',
         'transform': 'one identical proper rigid transform applied to both states of every pair; float32 native input',
         'code_sha256': sha256(__file__), 'source_encoder_lock_sha256': sha256(BASE / 'encoding_esm3/results.lock.json'),
         'heads_lock_sha256': sha256(BASE / 'heads/heads.lock.json'), 'weight_sha256': stage['sha256']})
    torch.set_num_threads(4)
    torch.manual_seed(20261008)
    model = StructureTokenEncoder(d_model=1024, n_heads=1, v_heads=128, n_layers=2, d_out=128, n_codes=4096).eval()
    model.load_state_dict(torch.load(ROOT / stage['path'], map_location='cpu', weights_only=True), strict=True)
    model.requires_grad_(False)
    projection = np.random.default_rng(20261008).normal(0, 1/8, (384, 64)).astype(np.float32)
    rows = read_jsonl(BASE / 'heldout_inputs.jsonl')
    pairs = read_jsonl(BASE / 'structure_pairs.jsonl')
    by_pair = defaultdict(list)
    for i, row in enumerate(rows):
        by_pair[row['pair_id']].append(i)
    features = np.full((len(rows), 64), np.nan)
    original = np.full_like(features, np.nan)
    tokens = np.full((len(rows), 2), -1, dtype=np.int64)
    original_tokens = np.full_like(tokens, -1)
    support = np.zeros(len(rows), dtype=bool)
    started, forwards, max_drift, label_changes = time.perf_counter(), 0, 0., 0
    unique_tokens = {}
    mismatch_evidence = []
    full_check = None
    for number, pair in enumerate(pairs, 1):
        indexes = by_pair[pair['pair_id']]
        old = np.load(BASE / 'encoding_esm3/pairs' / (pair_key(pair['pair_id'])+'.npz'))
        require(np.array_equal(old['indexes'], indexes), 'Original encoding row order differs')
        support[indexes] = old['support']
        original[indexes] = old['esm3']
        original_tokens[indexes] = old['query_tokens']
        for i in indexes:
            c = np.asarray(rows[i]['query_coordinates'])
            d = float(np.linalg.norm(c[0]-c[1]))
            moved = (c @ rotation.T + translation).astype(np.float32).astype(float)
            d2 = float(np.linalg.norm(moved[0]-moved[1]))
            max_drift = max(max_drift, abs(d2-d))
            label_changes += int((d < 8) != (d2 < 8))
        queries = sorted({p-1 for i in indexes if support[i] for p in rows[i]['positions']})
        if queries:
            arrays = backbones(pair)
            lookup = {p: k for k, p in enumerate(queries)}
            for state in ('A', 'B'):
                transformed = (arrays[state].astype(float) @ rotation.T + translation).astype(np.float32)
                require(np.array_equal(np.isfinite(transformed), np.isfinite(arrays[state])), 'Transform changed native mask')
                tensor = torch.from_numpy(transformed[None])
                with torch.inference_mode():
                    try:
                        z, t = query_encode(model, tensor, queries)
                    except ValueError as exc:
                        if 'KNN first-node tie' not in str(exc):
                            raise
                        z, t = model.encode(tensor)
                        z, t = z[0, queries], t[0, queries]
                    forwards += 1
                    if full_check is None:
                        full_z, full_t = model.encode(tensor)
                        error = float((z-full_z[0, queries]).abs().max())
                        require(error < 1e-5 and torch.equal(t, full_t[0, queries]), 'Transformed query/full mismatch')
                        full_check = {'max_abs_delta': error, 'tokens_equal': True}
                        forwards += 1
                z, t = z.numpy(), t.numpy()
                for i in indexes:
                    if not support[i] or rows[i]['state'] != state:
                        continue
                    p, q = [p-1 for p in rows[i]['positions']]
                    a, b = z[lookup[p]], z[lookup[q]]
                    features[i] = np.concatenate((a, b, np.abs(a-b))) @ projection
                    tokens[i] = [t[lookup[p]], t[lookup[q]]]
                    for endpoint, position in enumerate((p+1, q+1)):
                        key = (pair['pair_id'], state, position)
                        before, after = int(original_tokens[i, endpoint]), int(tokens[i, endpoint])
                        if key in unique_tokens:
                            require(unique_tokens[key] == (before, after), 'Inconsistent reused query token')
                        else:
                            unique_tokens[key] = (before, after)
                            if before != after:
                                mismatch_evidence.append({'pair_id': pair['pair_id'], 'state': state,
                                                          'position': position, 'original': before, 'transformed': after})
        dump(OUT / 'progress.json', {'pairs_done': number, 'pairs_total': len(pairs),
                                     'elapsed_seconds': time.perf_counter()-started})
        print(f'se3: {number}/{len(pairs)} pairs', flush=True)
    require(label_changes == 0 and np.isfinite(features[support]).all(), 'Invalid transformed features or geometry')
    predictions = {}
    for run in load(BASE / 'heads/training.json')['runs']:
        if run['track'] not in ('esm3', 'esm3_shuffled_labels'):
            continue
        head = dict(np.load(BASE / 'heads' / (run['run']+'.npz')))
        before = predict((original[support]-head['mean'])/head['scale'], head)
        after = predict((features[support]-head['mean'])/head['scale'], head)
        predictions[run['run']] = {'compared_states': len(before), 'changed_predictions': int((before != after).sum())}
    np.savez_compressed(OUT / 'transformed_features.npz', esm3=features, query_tokens=tokens, support=support)
    dump(OUT / 'token_mismatch_evidence.json', mismatch_evidence)
    summary = {'status': 'completed', 'pairs': len(pairs), 'scheduled_states': len(rows),
        'supported_states': int(support.sum()), 'unique_query_tokens_compared': len(unique_tokens),
        'unique_query_tokens_changed': len(mismatch_evidence), 'state_endpoint_token_comparisons': int(support.sum())*2,
        'state_endpoint_tokens_changed': int((tokens[support] != original_tokens[support]).sum()),
        'maximum_CA_distance_drift_angstrom': max_drift, 'geometric_labels_changed': label_changes,
        'geometry_states_checked': len(rows), 'head_predictions': predictions, 'full_forward_check': full_check,
        'forward_calls': forwards, 'elapsed_wall_seconds': time.perf_counter()-started,
        'primary_results_modified': False, 'heads_fitted': 0, 'GPU_jobs': 0, 'uploaded_bytes': 0,
        'interpretation': 'One predetermined SE(3) sample; numerical stability diagnostic, not a proof of exact invariance.'}
    dump(OUT / 'summary.json', summary)
    freeze_files(OUT, [p.name for p in OUT.iterdir() if p.is_file()], 'results.lock.json')
    print(summary, flush=True)


if __name__ == '__main__':
    main()
