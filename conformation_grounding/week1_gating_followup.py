"""Literature-first supplementary gate screen; never changes existing datasets."""
from __future__ import annotations

import hashlib
import itertools
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from .gating import DUAL, SINGLE, centroid_distance, direction, solve_prompt
from .geometry import read_chain
from .io import ROOT, dump, load, read_jsonl, sha256, stamp, write_jsonl

OUT = ROOT / 'experiments/week1_gating_followup_20261023'
CONFIG = ROOT / 'configs/week1_gating_followup_20261023.json'


def chemistry_tier(source, a, b):
    modified = set(source.get('methylated_pdbs', []))
    if (a in modified) != (b in modified):
        return 'excluded_preparation_chemistry_mismatch'
    if a in modified:
        return 'conditional_sitewise_methylation_unverified'
    return 'strict_literature_gate_geometry'


def map_groups(parsed, definition):
    groups, records = [], []
    for group in definition['groups']:
        positions = []
        for number in group:
            hits = [(p, m) for p, m in parsed['mapping'].items()
                    if m['auth_seq_id'] == str(number) and m['insertion_code'] in ('.', '?')]
            if len(hits) != 1:
                raise ValueError(f'author_residue_{number}_missing_or_ambiguous')
            p, record = hits[0]
            if record['residue_name'] != definition['expected_residues'][str(number)]:
                raise ValueError(f'author_residue_{number}_identity_mismatch')
            if record['occupancy'] != 1.0:
                raise ValueError(f'author_residue_{number}_partial_occupancy')
            positions.append(p)
            records.append({'canonical_position': p, **record})
        groups.append(positions)
    return groups, records


def measure_pair(a, b, definition):
    if a['chemical_sequence'] != b['chemical_sequence']:
        raise ValueError('full_construct_chemical_sequence_mismatch')
    if a['metadata']['disulfide_topology'] != b['metadata']['disulfide_topology']:
        raise ValueError('disulfide_topology_mismatch')
    ga, ma = map_groups(a, definition)
    gb, mb = map_groups(b, definition)
    if ga != gb:
        raise ValueError('author_to_sequence_positions_differ')
    distances, errors = {}, {}
    for state, parsed in [('A', a), ('B', b)]:
        centers = [np.stack([parsed['coords'][p] for p in group]).mean(0) for group in ga]
        distances[state] = float(np.linalg.norm(centers[1] - centers[0]))
        independent = centroid_distance({str(p): list(v) for p, v in parsed['independent'].items()},
                                        [[str(p) for p in g] for g in ga])
        errors[state] = abs(distances[state] - independent)
        if errors[state] > 1e-6:
            raise ValueError('independent_geometry_mismatch')
    return {'groups_positions': ga, 'mapping_A': ma, 'mapping_B': mb, 'distances': distances,
            'delta_angstrom': distances['B'] - distances['A'],
            'direction': direction(distances['B'] - distances['A']),
            'independent_error_max_angstrom': max(errors.values())}


def make_requests(qid, a, b, measurement):
    groups = [[f'chain_1:{p}:CA' for p in g] for g in measurement['groups_positions']]
    positions = {p for g in measurement['groups_positions'] for p in g}
    rendered = {s: {f'chain_1:{p}:CA': v['coords'][p].tolist() for p in positions}
                for s, v in [('A', a), ('B', b)]}
    requests, checks = [], []
    base = {'task': 'literature_gate_CA_distance', 'groups': groups, 'stable_band_angstrom': .5}
    for state in ('A', 'B'):
        coords = rendered[state]
        distance = measurement['distances'][state]
        cases = [
            ('coordinates', {**base, 'coordinates': coords}, distance),
            ('sequence_only', {**base, 'sequence': a['sequence']}, None),
            ('facts', {**base, 'distance_fact_angstrom': distance}, distance),
            ('se3', {**base, 'coordinates': {k: [v[2]+31, -v[0]-17, -v[1]+8] for k,v in coords.items()}}, distance),
            ('missing_atom', {**base, 'coordinates': {k:v for k,v in coords.items() if k != groups[-1][-1]}}, None),
        ]
        for variant, payload, expected in cases:
            prompt = SINGLE + json.dumps({**payload, 'protocol': 'single'}, separators=(',', ':'))
            result = solve_prompt(prompt)
            passed = result['abstain'] if expected is None else not result['abstain'] and abs(result['distance_angstrom'] - expected) < 1e-6
            rid = f'{qid}:{variant}:{state}'
            requests.append({'request_id': rid, 'question_id': qid, 'variant': variant, 'state': state, 'prompt': prompt})
            checks.append({'request_id': rid, 'passed': passed, 'expected_distance': expected, 'actual': result})
    for variant, sa, sb in [('dual', 'A', 'B'), ('swap', 'B', 'A'), ('identical', 'A', 'A')]:
        prompt = DUAL + json.dumps({**base, 'protocol': 'dual', 'coordinates_A': rendered[sa], 'coordinates_B': rendered[sb]}, separators=(',', ':'))
        expected = measurement['distances'][sb] - measurement['distances'][sa]
        result = solve_prompt(prompt)
        rid = f'{qid}:{variant}:AB'
        requests.append({'request_id': rid, 'question_id': qid, 'variant': variant, 'state': 'AB', 'prompt': prompt})
        checks.append({'request_id': rid, 'passed': abs(result['delta_angstrom'] - expected) < 1e-6 and result['direction'] == direction(expected), 'expected_delta': expected, 'actual': result})
    if not all(r['passed'] for r in checks):
        raise ValueError('request_control_failure')
    return requests, checks


def source_path(pdb):
    paths = [ROOT/'structures/raw'/f'{pdb}.cif', ROOT/'datasets/expanded_v2/structures/raw'/f'{pdb}.cif', OUT/'raw'/f'{pdb}.cif']
    return next((p for p in paths if p.exists()), paths[-1])


def main():
    if (OUT/'dataset.lock.json').exists():
        raise ValueError('Immutable output already exists; inspect rather than overwrite')
    protocol = load(OUT/'protocol.json')
    if protocol['config_sha256'] != sha256(CONFIG):
        raise ValueError('Premeasurement protocol changed')
    config = load(CONFIG)
    protected = load(ROOT/'review/week1_20261023/protected_inputs.sha256.json')
    protected['configs/gating_sites_v1.json'] = sha256(ROOT/'configs/gating_sites_v1.json')
    protected['experiments/gating_distance_dev_v1/dataset.lock.json'] = sha256(ROOT/'experiments/gating_distance_dev_v1/dataset.lock.json')
    split = read_jsonl(ROOT/'splits/family_holdout_v2/split_manifest.jsonl')
    test_pdbs = {p for r in split if r['split'] == 'test_candidate' for p in r['pdb_ids']}
    test_sequences = {r['sequence_group_id'] for r in split if r['split'] == 'test_candidate'}
    structures, audits, truths, requests, controls = [], [], [], [], []
    for source in config['sources']:
        anchor = next(r for r in split if r['dataset_root'] == source['development_anchor']['dataset_root'] and r['pair_id'] == source['development_anchor']['pair_id'])
        if anchor['split'] != 'development':
            raise ValueError('Development anchor required')
        parsed = {}
        for pdb in source['pdbs']:
            path = source_path(pdb)
            row = {'source': source['id'], 'pdb_id': pdb, 'path': str(path.relative_to(ROOT)), 'reference': {'kind': 'auth', 'chain': 'A'}}
            try:
                if pdb in test_pdbs:
                    raise ValueError('formal_test_PDB_overlap')
                row['sha256'] = sha256(path)
                value = read_chain(path, row['reference'])
                sequence_hash = hashlib.sha256(value['sequence'].encode()).hexdigest()
                if sequence_hash in test_sequences:
                    raise ValueError('formal_test_exact_sequence_overlap')
                if sequence_hash != anchor['sequence_group_id']:
                    raise ValueError('full_construct_differs_from_development_anchor')
                row.update(status='parsed', sequence_sha256=sequence_hash, sequence_length=len(value['sequence']), metadata=value['metadata'])
                parsed[pdb] = value
            except (ValueError, FileNotFoundError) as error:
                row.update(status='excluded', reason=str(error))
            structures.append(row)
        for pa, pb in itertools.combinations(source['pdbs'], 2):
            tier = chemistry_tier(source, pa, pb)
            for definition in source['definitions']:
                qid = f'w1gate:{source["id"]}:{pa}_{pb}:{definition["id"]}'
                row = {'question_id': qid, 'source': source['id'], 'pdb_A': pa, 'pdb_B': pb, 'definition': definition,
                       'chemistry_tier': tier, 'existing_PDB_pair': {pa,pb} == set(source['old_pair']),
                       'development_family_component_id': anchor['family_component_id'], 'source_doi': source['doi']}
                try:
                    if pa not in parsed or pb not in parsed:
                        raise ValueError('source_structure_not_eligible')
                    value = measure_pair(parsed[pa], parsed[pb], definition)
                    row['measurement'] = value
                    if tier.startswith('excluded'):
                        raise ValueError(tier)
                    row['status'] = 'included_strict' if tier.startswith('strict') else 'conditional_geometry_only'
                    truth = {**row, 'sequence_sha256': hashlib.sha256(parsed[pa]['sequence'].encode()).hexdigest()}
                    truths.append(truth)
                    if row['status'] == 'included_strict' and not row['existing_PDB_pair']:
                        req, qa = make_requests(qid, parsed[pa], parsed[pb], value)
                        requests.extend(req)
                        controls.extend(qa)
                except ValueError as error:
                    row.update(status='excluded', reason=str(error))
                audits.append(row)
    old_unchanged = all(sha256(ROOT/p) == h for p,h in protected.items())
    if not old_unchanged:
        raise ValueError('Protected original changed')
    strict_new = [r for r in truths if r['status'] == 'included_strict' and not r['existing_PDB_pair']]
    summary = {'created_at_utc': stamp(), 'candidate_structures': len(structures), 'candidate_PDB_pairs': sum(math.comb(len(s['pdbs']),2) for s in config['sources']),
               'candidate_definitions': len(audits), 'status_counts': dict(Counter(r['status'] for r in audits)),
               'new_strict_gate_questions': len(strict_new), 'new_strict_gate_PDB_pairs': len({(r['pdb_A'],r['pdb_B']) for r in strict_new}),
               'new_strict_exact_sequence_groups': len({r['sequence_sha256'] for r in strict_new}),
               'new_strict_family_components': len({r['development_family_component_id'] for r in strict_new}),
               'new_strict_direction_counts': dict(Counter(r['measurement']['direction'] for r in strict_new)),
               'requests': len(requests), 'deterministic_controls_passed': sum(r['passed'] for r in controls),
               'independent_error_max_angstrom': max((r['measurement']['independent_error_max_angstrom'] for r in truths),default=0),
               'protected_inputs_unchanged': old_unchanged, 'model_runs': 0, 'human_approved': 0, 'formal_test_authorized': False,
               'scope': 'development only; same-protein pairs share structures and are not independent samples; no generalization or biological accessibility claim',
               'excluded_reasons': dict(Counter(r.get('reason') for r in audits if r['status']=='excluded'))}
    for name, rows in [('structures', structures), ('source_audit', audits), ('truths_private', truths), ('requests', requests), ('deterministic_controls', controls)]:
        write_jsonl(OUT/f'{name}.jsonl', rows)
    dump(OUT/'protected_inputs.sha256.json', protected)
    dump(OUT/'summary.json', summary)
    dump(OUT/'dataset.lock.json', {'created_at_utc': stamp(), 'builder_sha256': sha256(Path(__file__)), 'config_sha256': sha256(CONFIG),
        'files': {p.relative_to(OUT).as_posix():sha256(p) for p in sorted(OUT.rglob('*')) if p.is_file()}})
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
