"""Replay all historical pilot candidate decisions using cached source structures."""
import hashlib
import json
from collections import Counter

import numpy as np

from .geometry import Reject, read_chain, sample_questions
from .io import ROOT, dump, load, read_jsonl, sha256, stamp, write_jsonl


def main():
    out = ROOT / 'review/week1_rejection_replay_20261023'
    if (out / 'audit.lock.json').exists():
        raise SystemExit('Replay already frozen')
    config = load(ROOT / 'runs/pilot_v1/effective_config.json')
    seen_sequences, seen_groups, cache = set(), set(), {}
    results, source_hashes = [], {}
    for item in read_jsonl(ROOT / 'data_manifest/audit.jsonl'):
        c = {k: v for k, v in item.items() if k not in ('candidate_index', 'status', 'reason', 'exception_type', 'pair_id')}
        status, reason, failure_type = 'accepted', '', ''
        try:
            if (c['source'], c['source_group']) in seen_groups:
                status, reason = 'skipped', 'source_group_already_in_pilot'
            else:
                chains = []
                for state in ('A', 'B'):
                    path = ROOT / 'structures/raw' / (c['pdb_' + state] + '.cif')
                    digest = sha256(path)
                    if digest != load(path.with_suffix('.cif.source.json'))['sha256']:
                        raise RuntimeError('Cached source checksum mismatch')
                    source_hashes[path.relative_to(ROOT).as_posix()] = digest
                    ref = c['reference_' + state]
                    key = (str(path), json.dumps(ref, sort_keys=True))
                    if key not in cache:
                        cache[key] = read_chain(path, ref)
                    chains.append(cache[key])
                a, b = chains
                if a['chemical_sequence'] != b['chemical_sequence']:
                    raise Reject('full_construct_sequence_mismatch')
                if a['metadata']['disulfide_topology'] != b['metadata']['disulfide_topology']:
                    raise Reject('disulfide_topology_mismatch')
                if a['metadata']['n_models'] != 1 or b['metadata']['n_models'] != 1:
                    raise Reject('multimodel_structure_out_of_scope')
                length = len(a['sequence'])
                if not config['min_length'] <= length <= config['max_length']:
                    raise Reject('sequence_length_outside_pilot_range')
                seq = hashlib.sha256(a['sequence'].encode()).hexdigest()
                if seq in seen_sequences:
                    raise Reject('exact_sequence_already_in_pilot')
                if len(set(a['coords']) & set(b['coords'])) / length < config['min_common_ca_fraction']:
                    raise Reject('insufficient_common_ca_coverage')
                # The immutable source queue supplies exactly the original dictionary order.
                original = read_jsonl(ROOT / 'data_manifest/candidates.jsonl')[item['candidate_index'] - 1]
                digest = hashlib.sha256(str(original).encode()).hexdigest()
                if int(digest[:8], 16) % 2:
                    a, b = b, a
                sample_questions(a, b, config, np.random.default_rng(config['seed'] + int(digest[:8], 16)))
                seen_sequences.add(seq)
                seen_groups.add((c['source'], c['source_group']))
        except Reject as exc:
            status, reason, failure_type = 'rejected', str(exc), 'Reject'
        except Exception as exc:
            status, reason, failure_type = 'audit_error', str(exc), type(exc).__name__
        matches = status == item['status'] and reason == item.get('reason', '')
        results.append({'candidate_index': item['candidate_index'], 'pdb_A': c['pdb_A'], 'pdb_B': c['pdb_B'],
                        'original_status': item['status'], 'original_reason': item.get('reason', ''),
                        'replay_status': status, 'replay_reason': reason, 'exception_type': failure_type,
                        'matches_historical_decision': matches})
        print(item['candidate_index'], status, 'MATCH' if matches else 'MISMATCH', flush=True)
    write_jsonl(out / 'decisions.jsonl', results)
    summary = {'date_local': '2026-10-23', 'candidates_replayed': len(results),
               'matched_decisions': sum(r['matches_historical_decision'] for r in results),
               'replay_status_counts': dict(Counter(r['replay_status'] for r in results)),
               'rejection_reasons': dict(Counter(r['replay_reason'] for r in results if r['replay_status'] == 'rejected')),
               'scope': 'Re-execution of original screening rules, not independent biological validation. No new pairs or model runs.'}
    dump(out / 'summary.json', summary)
    dump(out / 'source_hashes.json', source_hashes)
    dump(out / 'audit.lock.json', {'created_at_utc': stamp(),
        'script_sha256': sha256(__file__), 'files': {p.name: sha256(p) for p in out.iterdir() if p.is_file()}})
    print(json.dumps(summary, indent=2))
    if summary['matched_decisions'] != len(results):
        raise SystemExit('Candidate replay discrepancies require review')


if __name__ == '__main__':
    main()
