"""Verify a CSU response archive and score the matched coordinate scopes."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median
from zipfile import ZipFile

from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256, write_jsonl
from conformation_grounding.run import extract_json
from experiments.fullchain_contact_20261202.prepare import ARCHIVE, HERE
from experiments.fullchain_contact_20261202.runner import load_packet
from experiments.gap_closure_20261127.strong_panel import keyed, metric, pair_rows


REVIEW = ROOT / 'review/fullchain_contact_20261202'


def read_responses(archive, packet_hash, lock, shards):
    response_paths = {f'responses/{row["request_id"]}.json' for shard in shards for row in shard}
    manifest_paths = [f'shard-{i}/complete.json' for i in range(len(shards))]
    responses, manifests = [], []
    with ZipFile(archive) as bundle:
        if sorted(bundle.namelist()) != sorted(response_paths.union(manifest_paths)) or bundle.testzip() is not None:
            raise ValueError('Response archive has missing, extra, duplicated, or corrupt entries')
        for index, (shard, manifest) in enumerate(zip(shards, manifest_paths)):
            info = json.loads(bundle.read(manifest))
            if (info['shard'] != index or info['packet_manifest_sha256'] != packet_hash
                or info['responses'] != len(shard) or info['model'] != lock['model'] or info['dtype'] != lock['dtype']):
                raise ValueError(f'Wrong packet, runtime, or coverage in shard {index}')
            manifests.append(info)
            for req in shard:
                rid = req['request_id']
                row = json.loads(bundle.read(f'responses/{rid}.json'))
                if (any(row[key] != req[key] for key in ('request_id', 'prompt_sha256', 'coordinate_rows'))
                    or row['packet_manifest_sha256'] != packet_hash or row['shard'] != index or row['job'] != info['job']
                    or not 0 < row['input_tokens'] <= lock['max_input_tokens']
                    or not 0 < row['output_tokens'] <= lock['max_new_tokens']):
                    raise ValueError(f'Response does not match the frozen request or runtime: {rid}')
                try:
                    row['prediction'] = extract_json(row['raw_response'])
                    row['error'] = None
                except (TypeError, ValueError) as error:
                    row['prediction'] = None
                    row['error'] = f'original_protocol_parse_error: {error}'
                responses.append(row)
    return keyed(responses, 'request_id'), manifests


def score(archive, expected_sha):
    preflight = load(HERE / 'preflight.json')
    private = HERE / 'targets_private.jsonl'
    if sha256(archive) != expected_sha:
        raise ValueError('Received response archive does not match the independent CSU SHA-256')
    if sha256(private) != preflight['targets_sha256'] or sha256(ARCHIVE) != preflight['packet_sha256']:
        raise ValueError('Frozen inputs or private targets changed')
    lock, packet_hash, _, shards = load_packet(ARCHIVE)
    if packet_hash != preflight['packet_manifest_sha256']:
        raise ValueError('Packet manifest changed')
    replies, manifests = read_responses(archive, packet_hash, lock, shards)
    targets = keyed(read_jsonl(private), 'request_id')
    if targets.keys() != replies.keys() or any(replies[rid]['prompt_sha256'] != t['prompt_sha256']
                                             for rid, t in targets.items()):
        raise ValueError('Responses and local private targets do not match')

    metrics, by_scope = {}, {}
    for scope in ('local', 'full_chain'):
        selected = [t for t in targets.values() if t['scope'] == scope]
        responses = [replies[t['request_id']] for t in selected]
        pairs = [row | {'scope': scope} for row in pair_rows(selected, responses)]
        if len(pairs) != 64 or len(selected) != 128 or len({r['block_id'] for r in pairs}) != 32:
            raise ValueError(f'Unexpected experimental denominator for {scope}')
        by_scope[scope] = keyed(pairs, 'question_id')
        metrics[scope] = {
            'pair_accuracy': metric(pairs, 'pair_correct'),
            'evidence_pair_accuracy': metric(pairs, 'evidence_pair_correct'),
            'changed_pair_accuracy': metric([r for r in pairs if r['changed']], 'pair_correct'),
            'stable_pair_accuracy': metric([r for r in pairs if not r['changed']], 'pair_correct'),
            'state_label_correct': sum(row['state_label_correct'] for row in pairs),
            'state_technical_scoring_failures': sum(row['technical_scoring_failures'] for row in pairs),
            'missing_states': sum(row['missing_states'] for row in pairs),
            'input_tokens': {key: func([r['input_tokens'] for r in responses])
                             for key, func in (('min', min), ('median', median), ('max', max))},
            'inference_seconds_median': median(r['inference_seconds'] for r in responses),
        }

    local, full = (by_scope[key] for key in ('local', 'full_chain'))
    if local.keys() != full.keys():
        raise ValueError('The two scopes do not cover the same questions')
    differences, transition = [], Counter()
    for qid, base in local.items():
        expanded = full[qid]
        if any(base[key] != expanded[key] for key in ('pair_id', 'block_id', 'changed')):
            raise ValueError(f'The question changed between scopes: {qid}')
        differences.append(expanded | {k: int(expanded[field]) - int(base[field]) for k, field in (
            ('pair_delta', 'pair_correct'), ('evidence_delta', 'evidence_pair_correct'))})
        transition['both' if base['pair_correct'] and expanded['pair_correct'] else
                   'local_only' if base['pair_correct'] else 'full_only' if expanded['pair_correct'] else 'neither'] += 1
    summary = {'questions': len(local), 'conservative_groups': 32, 'responses': len(replies),
               'model': lock['model'], 'dtype': lock['dtype'], 'evidence_tolerance_angstrom': 0.5,
               'scope_metrics': metrics, 'paired_full_minus_local': {
                   'pair_accuracy': metric(differences, 'pair_delta'),
                   'evidence_pair_accuracy': metric(differences, 'evidence_delta'),
                   'label_pair_transitions': dict(transition)},
               'archive_sha256': expected_sha, 'packet_manifest_sha256': packet_hash,
               'targets_sha256': preflight['targets_sha256'], 'shards': manifests}
    write_jsonl(REVIEW / 'pair_scores.jsonl', [*local.values(), *full.values()])
    dump(REVIEW / 'summary.json', summary)
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--observed-sha256', required=True)
    args = parser.parse_args()
    score(args.archive, args.observed_sha256.lower())
