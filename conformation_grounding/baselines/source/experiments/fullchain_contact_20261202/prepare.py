"""Build the label-free CSU packet from the frozen 64-question contact panel."""

from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics
import zipapp

from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256, write_jsonl
from conformation_grounding.prompts import SINGLE_INSTRUCTION


NAME = 'fullchain_contact_20261202'
HERE = Path(__file__).resolve().parent
PUBLIC = HERE / 'packet'
ARCHIVE = ROOT / 'deliverables' / f'{NAME}.pyz'
FROZEN_PUBLIC = ROOT / 'experiments/scale_extension_20261129/strong_requests.jsonl'
FROZEN_REVIEW = ROOT / 'review/scale_extension_20261129/strong'
ANCHOR = FROZEN_REVIEW / 'qwen35_27b_bf16_archived_anchor.pair_scores.jsonl'
BASE_TARGETS = FROZEN_REVIEW / 'targets_private.jsonl'
MODEL_LOCK = ROOT / 'deliverables/functional_all_qwen9b_cpu_20261201/parent/base.lock.json'


def digest_text(value):
    return hashlib.sha256(value.encode('utf-8')).hexdigest()


def prepare():
    anchor = {row['question_id']: row for row in read_jsonl(ANCHOR)}
    blocks = defaultdict(list)
    for qid, row in anchor.items():
        blocks[row['block_id']].append(qid)
    if len(anchor) != 64 or len(blocks) != 32 or any(
        sorted(anchor[qid]['changed'] for qid in qids) != [False, True] for qids in blocks.values()
    ):
        raise ValueError('The frozen anchor is not the expected balanced 64-question panel')

    base_requests = {(row['question_id'], row['state']): row for row in read_jsonl(FROZEN_PUBLIC)
                     if row['question_id'] in anchor}
    targets = {row['request_id']: row for row in read_jsonl(BASE_TARGETS) if row['question_id'] in anchor}
    if len(base_requests) != 128 or len(targets) != 128:
        raise ValueError('The frozen anchor does not have exactly 128 state inputs and targets')

    source_checksums = {str(path.relative_to(ROOT).as_posix()): sha256(path)
                        for path in (ANCHOR, FROZEN_PUBLIC, BASE_TARGETS)}
    manifest_paths = {}
    normalized = {}
    requests_by_block = defaultdict(list)
    private = []
    row_counts = defaultdict(list)
    for qid, source in sorted(anchor.items()):
        pair = source['pair_id']
        dataset, local_id = pair.rsplit('::', 1)
        block = source['block_id']
        if dataset not in manifest_paths:
            path = ROOT / dataset / 'data_manifest/pilot_manifest.jsonl'
            manifest_paths[dataset] = {row['pair_id']: row for row in read_jsonl(path)}
            source_checksums[path.relative_to(ROOT).as_posix()] = sha256(path)
        if pair not in normalized:
            path = ROOT / dataset / 'structures/normalized' / f'{local_id}.json'
            digest = sha256(path)
            if digest != manifest_paths[dataset][local_id]['normalized_sha256']:
                raise ValueError(f'Normalized structure checksum mismatch for {pair}')
            source_checksums[path.relative_to(ROOT).as_posix()] = digest
            normalized[pair] = load(path)
        norm = normalized[pair]
        positions = norm['positions']
        if len(set(positions)) != len(positions) or any(
            set(norm[f'coordinates_{state}']) != {str(pos) for pos in positions} for state in ('A', 'B')
        ):
            raise ValueError(f'Common mapped Cα positions do not match both coordinate tables for {pair}')
        truth = {}
        for state in ('A', 'B'):
            base = base_requests[qid, state]
            target = targets[base['request_id']]
            prompt = base['prompt']
            if (not prompt.startswith(SINGLE_INSTRUCTION) or digest_text(prompt) != base['prompt_sha256']
                or any(base[key] != target[key] for key in ('question_id', 'state', 'prompt_sha256'))
                or target['block_id'] != block or target['pair_id'] != pair
                or target['condition'] != 'coordinates' or target['protocol'] != 'single'
                or target['expected_abstain'] or target['pool'] != 'main_heldout'):
                raise ValueError(f'Frozen request alignment failed for {qid} state {state}')
            payload = json.loads(prompt[len(SINGLE_INSTRUCTION):])
            all_coords = {f'chain_1:{p}:CA': norm[f'coordinates_{state}'][str(p)] for p in positions}
            local_coords = payload['coordinates']
            query = payload['query_atoms']
            query_positions = [int(atom.split(':')[1]) for atom in query]
            expected_local = {f'chain_1:{p}:CA' for p in positions
                              if any(abs(p - q) <= 2 for q in query_positions)}
            cutoff = payload['contact_cutoff_angstrom']
            if (set(payload) != {'task', 'sequence', 'query_atoms', 'contact_cutoff_angstrom', 'coordinates'}
                or payload['task'] != 'ca_contact' or payload['sequence'] != norm['sequence']
                or query != target['atom_pair'] or cutoff != 8.0 or set(local_coords) != expected_local
                or not all(all_coords.get(atom) == xyz for atom, xyz in local_coords.items())
                or len(local_coords) >= len(all_coords) or not set(query) <= set(local_coords)):
                raise ValueError(f'Coordinate-only expansion check failed for {qid} state {state}')
            distance = math.dist(*(all_coords[atom] for atom in query))
            answer = 'contact' if distance < cutoff else 'no_contact'
            if not math.isclose(distance, target['distance_angstrom'], abs_tol=1e-9) or answer != target['answer']:
                raise ValueError(f'Geometry check disagrees with the frozen truth for {qid} state {state}')
            truth[state] = answer
            full = SINGLE_INSTRUCTION + json.dumps({**payload, 'coordinates': all_coords},
                                                   separators=(',', ':'), allow_nan=False)
            for scope, text, count in (('local', prompt, len(local_coords)), ('full_chain', full, len(all_coords))):
                request_id = digest_text(f'{NAME}/{base["request_id"]}/{scope}')[:32]
                prompt_hash = digest_text(text)
                requests_by_block[block].append({'request_id': request_id, 'prompt': text,
                                                 'prompt_sha256': prompt_hash, 'coordinate_rows': count})
                private.append({**target, 'source_request_id': target['request_id'], 'request_id': request_id,
                                'scope': scope, 'prompt_sha256': prompt_hash})
                row_counts[scope].append(count)
        if (truth['A'] != truth['B']) != source['changed']:
            raise ValueError(f'Frozen change stratum disagrees with the verified states for {qid}')

    PUBLIC.mkdir(exist_ok=True)
    weights = [0] * 4
    shards = [[] for _ in weights]
    weighted_blocks = [(sum(len(r['prompt']) for r in rows), block, rows)
                       for block, rows in requests_by_block.items()]
    for weight, _, rows in sorted(weighted_blocks, reverse=True):
        index = min((i for i, shard in enumerate(shards) if len(shard) < 64), key=weights.__getitem__)
        shards[index].extend(rows)
        weights[index] += weight
    for index, rows in enumerate(shards):
        write_jsonl(PUBLIC / f'requests-{index}.jsonl', sorted(rows, key=lambda row: row['request_id']))
    (PUBLIC / '__main__.py').write_bytes((HERE / 'runner.py').read_bytes())
    (PUBLIC / 'checkpoint.lock.json').write_bytes(MODEL_LOCK.read_bytes())
    public_files = ['__main__.py', 'checkpoint.lock.json', *(f'requests-{i}.jsonl' for i in range(len(shards)))]
    lock = {'name': NAME, 'shards': [len(shard) for shard in shards], 'model': 'Qwen3.5-9B',
            'dtype': 'float16', 'max_input_tokens': 32768, 'max_new_tokens': 256, 'prefill_chunk_size': 512,
            'wall_minutes_per_shard': 90, 'max_concurrent_shards': 2,
            'files': {name: sha256(PUBLIC / name) for name in public_files}}
    dump(PUBLIC / 'packet.lock.json', lock)
    write_jsonl(HERE / 'targets_private.jsonl', private)
    ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
    zipapp.create_archive(PUBLIC, ARCHIVE, compressed=True)
    info = {'questions': len(anchor), 'groups': len(blocks), 'requests': len(private),
            'requests_by_scope': dict(Counter(row['scope'] for row in private)),
            'coordinate_rows': {scope: {'min': min(counts), 'median': statistics.median(counts), 'max': max(counts)}
                                for scope, counts in row_counts.items()},
            'packet_sha256': sha256(ARCHIVE), 'packet_manifest_sha256': sha256(PUBLIC / 'packet.lock.json'),
            'targets_sha256': sha256(HERE / 'targets_private.jsonl'), 'source_sha256': source_checksums,
            'shard_prompt_chars': weights}
    dump(HERE / 'preflight.json', info)
    print(json.dumps({key: value for key, value in info.items() if key != 'source_sha256'}, indent=2))


if __name__ == '__main__':
    prepare()
