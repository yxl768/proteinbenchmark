"""ESM3 round trip on every eligible chain pair in both current frozen pools."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np

from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256, stamp, write_jsonl
from conformation_grounding.paper_protocol import digest_text, verify_plan
from conformation_grounding.prompts import parse_payload
from evaluation.heldout_representations_20261106 import backbones, pair_key
from evaluation.offline_representation import PLAN, RELEASE, block_means, conservative_blocks, freeze_files, require, verify_files
from evaluation.score_heldout_representations_20261106 import bootstrap


DEFAULT = ROOT / 'experiments/local_followup_20261107/esm3_reconstruction'
POOLS = ('main_development', 'main_heldout')


def visible_inputs():
    cohorts = load(PLAN / 'cohorts.json')
    manifest = {p['pair_id']: p for p in read_jsonl(RELEASE / 'contact/manifest.jsonl')}
    rows, pairs = [], {}
    with (PLAN / 'contact_requests.jsonl').open(encoding='utf8') as stream:
        for line in stream:
            r = json.loads(line)
            if r['pool'] not in POOLS or r['condition'] != 'coordinates':
                continue
            pid = r['pair_id']
            require(r['protocol'] == 'single' and r['state'] in ('A', 'B') and digest_text(r['prompt']) == r['prompt_sha256'], 'Invalid coordinate request')
            payload = parse_payload(r['prompt'])
            protein = manifest[pid]
            require(payload['sequence'] == protein['sequence'] and r['sequence_group_id'] == protein['sequence_group_id'], 'Wrong sequence')
            pair = {k: protein[k] for k in ('pair_id', 'sequence', 'raw_states')}
            pair.update({k: r[k] for k in ('pool', 'homology_component_id', 'dependency_group_id')}, sequence_group_ids=[r['sequence_group_id']])
            require(pairs.setdefault(pid, pair) == pair, 'Inconsistent pair identity')
            row = {k: r[k] for k in ('question_id', 'pair_id', 'pool', 'state', 'request_id', 'prompt_sha256')}
            atoms = payload['query_atoms']
            require(len(atoms) == 2 and all(a.split(':')[::2] == ['chain_1', 'CA'] for a in atoms) and payload['contact_cutoff_angstrom'] == 8., 'Unexpected task')
            rows.append(dict(row, positions=[int(a.split(':')[1]) for a in atoms], query_coordinates=[payload['coordinates'][a] for a in atoms]))
    for pool in POOLS:
        selected = [r for r in rows if r['pool'] == pool]
        qids = cohorts[pool]['full_question_ids']
        require(Counter((r['question_id'], r['state']) for r in selected) == Counter((q, s) for q in qids for s in ('A', 'B')), 'Incomplete frozen pool')
        blocks = conservative_blocks([p for p in pairs.values() if p['pool'] == pool])
        for r in selected:
            r['block_id'] = blocks[r['pair_id']]
    return rows, pairs


def models(encoder_path, decoder_path):
    import torch
    from esm.models.vqvae import StructureTokenDecoder, StructureTokenEncoder

    encoder = StructureTokenEncoder(d_model=1024, n_heads=1, v_heads=128, n_layers=2, d_out=128, n_codes=4096).eval()
    encoder.load_state_dict(torch.load(encoder_path, map_location='cpu', weights_only=True), strict=True)
    decoder = StructureTokenDecoder(d_model=1280, n_heads=20, n_layers=30).eval()
    decoder.load_state_dict(torch.load(decoder_path, map_location='cpu', weights_only=True, mmap=True), strict=True, assign=True)
    return encoder.requires_grad_(False), decoder.requires_grad_(False)


def encode(output):
    import torch
    from esm.utils.constants.esm3 import VQVAE_SPECIAL_TOKENS

    started = time.perf_counter()
    verify_plan(PLAN)
    enc = load(ROOT / 'resources/esm3_encoder/staging.json')
    dec = load(ROOT / 'resources/esm3_decoder/staging.json')['files'][0]
    for record in (enc, dec):
        with (ROOT / record['path']).open('rb') as f:
            require(hashlib.file_digest(f, 'sha256').hexdigest() == record['sha256'], 'Checkpoint changed')
    spec = {'source_plan': sha256(PLAN / 'experiment.lock.json'), 'code_sha256': sha256(__file__),
            'source_manifest': sha256(RELEASE / 'contact/manifest.jsonl'), 'encoder': enc['sha256'], 'decoder': dec['sha256'],
            'cohorts': list(POOLS), 'eligibility': 'Both full sequence-indexed N/CA/C backbones are finite with occupancy 1 and no alternate locations, length <=512. Same rule as the earlier component experiment; all current pairs screened.',
            'procedure': 'Official full structure encoder -> structure tokens only -> official decoder. No coordinate or sequence supplied to the decoder. No truncation, imputation or fitting. Measure raw reconstructed CA distances.',
            'scoring': 'Paired both-state contact using <8 angstrom, change/stable and eligible coverage. Equal questions within pair, pairs within locked full-pool block and equal blocks. 5000 block bootstrap draws, seed 20261106. Also report full-pool coverage-limited score treating unavailable as incorrect.',
            'old_protocol': sha256(ROOT / 'experiments/esm3_reconstruction_dev_v1/protocol.json')}
    if (output / 'protocol.json').exists():
        require(load(output / 'protocol.json')['spec'] == spec, 'Changed reconstruction protocol on resume')
    else:
        dump(output / 'protocol.json', dict(frozen_at_utc=stamp(), spec=spec))
    if (output / 'encoding.lock.json').exists():
        verify_files(output, 'encoding.lock.json')
        return
    rows, pairs = visible_inputs()
    write_jsonl(output / 'visible_queries.jsonl', rows)
    torch.set_num_threads(4)
    torch.manual_seed(20261008)
    encoder = decoder = None
    folder = output / 'pairs'
    folder.mkdir(exist_ok=True)
    audit = []
    for n, (pid, pair) in enumerate(sorted(pairs.items()), 1):
        key = pair_key(pid)
        receipt, result = folder / (key+'.json'), folder / (key+'.npz')
        if receipt.exists():
            record = load(receipt)
            require(record['pair_id'] == pid and (record['reason'] != 'eligible' or sha256(result) == record['sha256']), 'Changed reconstruction shard')
        else:
            length = len(pair['sequence'])
            record = dict(pair_id=pid, pool=pair['pool'], length=length, reason='length_over_512')
            if length <= 512:
                arrays = backbones(pair)
                missing = {s: int((~np.isfinite(a).all((1, 2))).sum()) for s, a in arrays.items()}
                record.update(ineligible_residue_counts=missing, reason='incomplete_backbone')
                if not any(missing.values()):
                    if encoder is None:
                        encoder, decoder = models(ROOT / enc['path'], ROOT / dec['path'])
                    saved = {}
                    with torch.inference_mode():
                        for state, xyz in arrays.items():
                            _, tokens = encoder.encode(torch.from_numpy(xyz[None]))
                            wrapped = torch.cat([torch.tensor([[VQVAE_SPECIAL_TOKENS['BOS']]]), tokens,
                                                 torch.tensor([[VQVAE_SPECIAL_TOKENS['EOS']]])], dim=1)
                            decoded = decoder.decode(wrapped)['bb_pred'][0, 1:-1].numpy().copy()
                            require(decoded.shape == xyz.shape and np.isfinite(decoded).all(), 'Invalid decoded backbone')
                            saved['decoded_'+state] = decoded
                            saved['tokens_'+state] = tokens[0].numpy().copy()
                    tmp = result.with_suffix('.tmp.npz')
                    np.savez_compressed(tmp, **saved)
                    tmp.replace(result)
                    record.update(reason='eligible', sha256=sha256(result))
            dump(receipt, record)
        audit.append(record)
        if n % 20 == 0 or n == len(pairs):
            print(f'{n}/{len(pairs)} screened, {sum(r["reason"] == "eligible" for r in audit)} decoded, {time.perf_counter()-started:.1f}s', flush=True)
    write_jsonl(output / 'eligibility.jsonl', audit)
    dump(output / 'encoding.json', dict(session_wall_seconds=time.perf_counter()-started, torch=torch.__version__,
         numpy=np.__version__, pairs=len(audit), decoded_pairs=sum(r['reason'] == 'eligible' for r in audit), GPU_hours=0, upload_bytes=0, paid_API_calls=0))
    freeze_files(output, [p.relative_to(output).as_posix() for p in output.rglob('*') if p.is_file()], 'encoding.lock.json')


def score(output):
    verify_files(output, 'encoding.lock.json')
    verify_plan(PLAN)
    scored = output / 'scored'
    if (scored / 'results.lock.json').exists():
        verify_files(scored)
        return
    visible = read_jsonl(output / 'visible_queries.jsonl')
    audit = {r['pair_id']: r for r in read_jsonl(output / 'eligibility.jsonl')}
    targets = {r['request_id']: r for r in read_jsonl(PLAN / 'contact_targets_evaluator_only.jsonl') if r['pool'] in POOLS and r['condition'] == 'coordinates'}
    require({r['request_id'] for r in visible} == set(targets) and len(visible) == len(targets), 'Wrong scoring cohort')
    by_pair = defaultdict(list)
    for r in visible:
        by_pair[r['pair_id']].append(r)
    questions = []
    for pid, local in by_pair.items():
        eligible = audit[pid]['reason'] == 'eligible'
        arrays = {}
        if eligible:
            with np.load(output / 'pairs' / (pair_key(pid)+'.npz')) as z:
                arrays = {s: z['decoded_'+s] for s in ('A', 'B')}
        units = defaultdict(dict)
        for r in local:
            t = targets[r['request_id']]
            require(all(t[k] == r[k] for k in ('pair_id', 'question_id', 'state', 'pool', 'prompt_sha256')), 'Bad target alignment')
            d = math.dist(*r['query_coordinates'])
            require(abs(d-t['distance_angstrom']) < 1e-8 and (d < 8) == (t['answer'] == 'contact'), 'Coordinate label mismatch')
            measured = None
            if eligible:
                i, j = [k-1 for k in r['positions']]
                xyz = arrays[r['state']]
                measured = math.dist(xyz[i, 1].astype(float), xyz[j, 1].astype(float))
            units[r['question_id']][r['state']] = dict(original=d, decoded=measured)
        for qid, states in units.items():
            a, b = states['A'], states['B']
            truth = (a['original'] < 8., b['original'] < 8.)
            change = {(False, True): 'gained', (True, False): 'lost', (True, True): 'retained', (False, False): 'absent'}[truth]
            questions.append(dict(pool=local[0]['pool'], question_id=qid, pair_id=pid, block_id=local[0]['block_id'], eligible=eligible, change=change,
                 states=states, correct=eligible and (a['decoded'] < 8., b['decoded'] < 8.) == truth,
                 distance_mae=float(np.mean([abs(v['original']-v['decoded']) for v in states.values()])) if eligible else None,
                 delta_absolute_error=abs((b['decoded']-a['decoded'])-(b['original']-a['original'])) if eligible else None))
    summary = {}
    for pool in POOLS:
        data = [r for r in questions if r['pool'] == pool]
        eligible = [r for r in data if r['eligible']]
        def stats(rows, field='correct'):
            values = [dict(r, correct=r[field]) for r in rows]
            result = bootstrap(list(block_means(values).values()))
            if result['blocks'] < 2:
                result['ci95'] = None
            return dict(**result, questions=len(rows), pairs=len({r['pair_id'] for r in rows}),
                        numerator=sum(r['correct'] for r in rows) if field == 'correct' else None)
        summary[pool] = {'pairs_by_eligibility': dict(Counter(r['reason'] for r in audit.values() if r['pool'] == pool)),
              'coverage_limited_all_scheduled': stats(data), 'eligible': stats(eligible),
              'eligible_changed': stats([r for r in eligible if r['change'] in ('gained', 'lost')]),
              'eligible_stable': stats([r for r in eligible if r['change'] in ('absent', 'retained')]),
              'eligible_distance_MAE_angstrom': stats(eligible, 'distance_mae'), 'eligible_delta_MAE_angstrom': stats(eligible, 'delta_absolute_error')}
    write_jsonl(scored / 'questions_private.jsonl', questions)
    dump(scored / 'summary.json', dict(encoding_lock=sha256(output/'encoding.lock.json'), pools=summary))
    freeze_files(scored, ['questions_private.jsonl', 'summary.json'], 'results.lock.json')
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('encode', 'score'))
    parser.add_argument('--output', type=Path, default=DEFAULT)
    args = parser.parse_args()
    (encode if args.stage == 'encode' else score)(args.output)
