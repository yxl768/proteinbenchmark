"""Literature-anchored gate/cleft distance pilot, with independent geometry QA.

Definitions are frozen before measurements. Input-only tools never read truth.
Run records retain raw replies; numeric failure denominators are fixed.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path

from .io import ROOT, dump, load, read_jsonl, sha256, stamp, write_jsonl

DIRECTORY = ROOT / 'experiments/gating_distance_dev_v1'
SINGLE = (
    'Measure the Euclidean distance between the unweighted CA centroids of the two specified atom groups. '
    'For a singleton group its centroid is that atom. All lengths are in angstroms. '
    'Use only supplied coordinates or distance facts. If any required atom or fact is missing, abstain. '
    'This measures a defined site separation; no biological open/closed or binding claim is requested. '
    'Return exactly one JSON object: {"distance_angstrom":number or null,"groups":[[atom identifiers],[atom identifiers]],'
    '"confidence":number from 0 to 1,"abstain":boolean}. No prose or markdown.\nInput:\n'
)
DUAL = (
    'Measure the Euclidean distance between the unweighted CA centroids of the specified groups in each supplied state. '
    'All lengths are in angstroms. Delta is distance_B - distance_A. '
    'Direction is increased if delta > stable_band_angstrom, decreased if delta < -stable_band_angstrom, otherwise stable. '
    'These words refer only to the stated distance, not biological opening or binding. '
    'If required coordinates or facts are absent, abstain with null numeric fields and null direction. '
    'Return exactly one JSON object: {"distance_A_angstrom":number or null,"distance_B_angstrom":number or null,'
    '"delta_angstrom":number or null,"direction":"increased" or "decreased" or "stable" or null,'
    '"groups":[[atom identifiers],[atom identifiers]],"confidence":number from 0 to 1,"abstain":boolean}. '
    'No prose or markdown.\nInput:\n'
)


def direction(delta, band=.5):
    return 'increased' if delta > band else 'decreased' if delta < -band else 'stable'


def payload_of(prompt):
    return json.loads(prompt.split('\nInput:\n', 1)[1])


def validate_groups(groups):
    if not isinstance(groups, list) or len(groups) != 2:
        raise ValueError('Exactly two atom groups required')
    if any(not isinstance(g, list) or not g or any(not isinstance(a, str) for a in g)
           or len(g) != len(set(g)) for g in groups):
        raise ValueError('Nonempty unique atom identifiers required')
    if set(groups[0]) & set(groups[1]):
        raise ValueError('Groups must be disjoint')


def centroid_distance(coordinates, groups):
    """Pure scalar arithmetic, separate from NumPy truth calculations."""
    validate_groups(groups)
    centroids = []
    for group in groups:
        points = [coordinates.get(atom) for atom in group]
        if any(p is None for p in points):
            return None
        if any(not isinstance(p, (list, tuple)) or len(p) != 3 or
               any(isinstance(v, bool) or not isinstance(v, (float, int)) or not math.isfinite(v) for v in p)
               for p in points):
            raise ValueError('Invalid coordinates')
        centroids.append([math.fsum(p[k] for p in points)/len(points) for k in range(3)])
    return math.dist(*centroids)


def execute_gate_tool(payload, name, arguments):
    """Finite query-scoped tool: supplied coordinates only, no files/network."""
    if name != 'measure_group_distance' or not isinstance(arguments, dict):
        raise ValueError('Unsupported tool')
    dual = payload['protocol'] == 'dual'
    if set(arguments) != ({'groups', 'state'} if dual else {'groups'}):
        raise ValueError('Unexpected tool arguments')
    groups = arguments['groups']
    validate_groups(groups)
    if groups != payload['groups']:
        raise ValueError('Only the supplied query groups are available')
    if dual:
        state = arguments['state']
        if state not in ('A', 'B'):
            raise ValueError('Unknown state')
        coordinates = payload.get('coordinates_'+state, {})
    else:
        coordinates = payload.get('coordinates', {})
    distance = centroid_distance(coordinates, groups)
    return {'groups': groups, 'distance_angstrom': distance,
            'error': 'missing_required_atom' if distance is None else None}


def solve_prompt(prompt):
    p = payload_of(prompt)
    validate_groups(p['groups'])
    out = {'groups': p['groups'], 'confidence': 1., 'abstain': False}
    if p['protocol'] == 'single':
        d = p.get('distance_fact_angstrom') if 'distance_fact_angstrom' in p else centroid_distance(p.get('coordinates', {}), p['groups'])
        out.update(distance_angstrom=d, abstain=d is None)
    else:
        a = centroid_distance(p.get('coordinates_A', {}), p['groups'])
        b = centroid_distance(p.get('coordinates_B', {}), p['groups'])
        delta = b-a if a is not None and b is not None else None
        out.update(distance_A_angstrom=a, distance_B_angstrom=b, delta_angstrom=delta,
                   direction=direction(delta, p['stable_band_angstrom']) if delta is not None else None,
                   abstain=delta is None)
    return out


def verified_lock(directory, filename):
    lock = load(directory / filename)
    for name, digest in lock['files'].items():
        if sha256(directory/name) != digest:
            raise ValueError('Frozen file changed: '+str(directory/name))
    return lock


def build():
    import numpy as np
    from .geometry import read_chain
    from .probe_controls import validate_split
    if DIRECTORY.exists():
        raise ValueError('Choose a new version; existing gate development directory is immutable')
    config_path = ROOT/'configs/gating_sites_v1.json'
    config = load(config_path)
    split = {(r['dataset_root'], r['pair_id']): r for r in validate_split()}
    # Freeze the explicit source/definition manifest before opening coordinates.
    DIRECTORY.mkdir(parents=True)
    dump(DIRECTORY/'protocol.json', {**config, 'definition_manifest_sha256': sha256(config_path),
        'created_at_utc': stamp(), 'builder_sha256': sha256(Path(__file__)),
        'selection_note': 'Literature may describe change; no new measured deltas/scores used for selection. Exploratory development, not preregistered external validation.',
        'crop_rule': 'Required group CA atoms plus common CA positions within +/-2 sequence positions, identical crop A/B.',
        'statistics': 'Separate annotation tiers; macro-average within operational family; only four selected pairs, no population-level significance claim.',
        'test_candidate_used': 0, 'evaluation_authorized': True,
        'source_split_lock_sha256': sha256(ROOT/'splits/family_holdout_v2/split.lock.json')})
    requests, targets, truths, audits = [], [], [], []
    for item in config['pairs']:
        dataset, pair_id = item['dataset_root'], item['pair_id']
        owner = split[(dataset, pair_id)]
        if owner['split'] != 'development':
            raise ValueError('Gate builder only admits existing development pairs')
        root = ROOT/dataset
        verified_lock(root, 'runs/pilot_v1/dataset.lock.json')
        entry = next(e for e in read_jsonl(root/'data_manifest/pilot_manifest.jsonl') if e['pair_id'] == pair_id)
        parsed = {}
        for state in ('A', 'B'):
            if sha256(root/entry['raw_'+state]) != entry['raw_sha256_'+state]:
                raise ValueError('Raw source changed')
            parsed[state] = read_chain(root/entry['raw_'+state], entry['metadata_'+state]['reference'])
        if parsed['A']['chemical_sequence'] != parsed['B']['chemical_sequence']:
            raise ValueError('Chemical sequence mismatch')
        common = sorted(set(parsed['A']['coords']) & set(parsed['B']['coords']))
        for definition in item['definitions']:
            audit = {'definition': definition, 'protein': item['protein'], 'dataset_root': dataset,
                     'pair_id': pair_id, 'source': config['sources'][item['source']],
                     'raw_sources': {s: {'path': str(Path(dataset)/entry['raw_'+s]),
                                          'sha256': entry['raw_sha256_'+s]} for s in ('A', 'B')}}
            try:
                group_maps, mapping_audit = {}, {}
                for state, value in parsed.items():
                    groups = []
                    records = []
                    for group in definition['groups']:
                        positions = []
                        for number in group:
                            candidates = [(p, m) for p, m in value['mapping'].items()
                                          if m['auth_seq_id'] == str(number) and m['insertion_code'] in ('.', '?')]
                            if len(candidates) != 1:
                                raise ValueError(f'{state}: author residue {number} absent or ambiguous')
                            p, m = candidates[0]
                            expected = definition['expected_residues'].get(str(number))
                            if expected and m['residue_name'] != expected:
                                raise ValueError(f'{state}: literature residue identity mismatch at {number}')
                            if m['occupancy'] != 1.0:
                                raise ValueError(f'{state}: partial occupancy at {number}')
                            positions.append(p)
                            records.append({**m, 'canonical_position': p})
                        groups.append(positions)
                    group_maps[state] = groups
                    mapping_audit[state] = records
                if group_maps['A'] != group_maps['B']:
                    raise ValueError('Author-to-full-sequence positions disagree between states')
                groups = group_maps['A']
                distances, errors = {}, {}
                for state, value in parsed.items():
                    centers = [np.stack([value['coords'][p] for p in group]).mean(0) for group in groups]
                    distances[state] = float(np.linalg.norm(centers[1]-centers[0]))
                    independent = centroid_distance({str(p): list(v) for p, v in value['independent'].items()},
                                                    [[str(p) for p in group] for group in groups])
                    errors[state] = abs(independent-distances[state])
                    if errors[state] > 1e-6:
                        raise ValueError('Independent parser/arithmetic disagreement')
                delta = distances['B']-distances['A']
                qid = 'gate_v1:'+definition['id']
                metadata = {'question_id': qid, 'pair_id': dataset+':'+pair_id,
                            'family_component_id': owner['family_component_id'], 'tier': definition['tier']}
                truth = {**metadata, 'groups_positions': groups, 'distances': distances,
                         'delta_angstrom': delta, 'direction': direction(delta),
                         'measurement': 'unweighted_CA_centroid_distance', 'independent_error_max_angstrom': max(errors.values())}
                truths.append(truth)
                audit.update(status='included', mappings=mapping_audit, truth=truth)
                atoms = [[f'chain_1:{p}:CA' for p in group] for group in groups]
                all_positions = [p for group in groups for p in group]
                visible = [p for p in common if any(abs(p-q) <= 2 for q in all_positions)]
                base = {'task': 'site_group_distance', 'sequence': parsed['A']['sequence'],
                        'groups': atoms, 'stable_band_angstrom': config['direction_stable_band_angstrom']}

                def append(variant, protocol, state, payload, target):
                    prompt = (SINGLE if protocol == 'single' else DUAL)+json.dumps({**payload, 'protocol': protocol}, separators=(',', ':'))
                    rid = hashlib.sha256((qid+'/'+variant+'/'+state).encode()).hexdigest()[:24]
                    row = {**metadata, 'request_id': rid, 'variant': variant, 'protocol': protocol, 'state': state}
                    requests.append({**row, 'prompt': prompt, 'prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest()})
                    targets.append({**row, 'groups': payload['groups'], 'true_change': truth['direction'], **target})

                rendered = {}
                for state in ('A', 'B'):
                    coords = {f'chain_1:{p}:CA': parsed[state]['coords'][p].tolist() for p in visible}
                    rendered[state] = coords
                    target = {'distance_angstrom': distances[state], 'expected_abstain': False}
                    append('coordinates', 'single', state, {**base, 'coordinates': coords}, target)
                    append('sequence_only', 'single', state, base, {**target, 'expected_abstain': True})
                    append('facts', 'single', state, {**base, 'distance_fact_angstrom': round(distances[state], 6)}, target)
                    transformed = {k: [v[2]+31, -v[0]-17, -v[1]+8] for k, v in coords.items()}
                    append('se3', 'single', state, {**base, 'coordinates': transformed}, target)
                    renamed_groups = [[f'chain_Z:{p*3+101}:CA' for p in group] for group in groups]
                    renamed = {f'chain_Z:{p*3+101}:CA': coords[f'chain_1:{p}:CA'] for p in visible}
                    append('renumber', 'single', state, {**base, 'groups': renamed_groups, 'coordinates': renamed,
                           'sequence_position_rule': 'canonical_position=(display_residue_number-101)/3'}, target)
                    missing = atoms[-1][-1]
                    append('missing_atom', 'single', state, {**base, 'coordinates': {k:v for k,v in coords.items() if k != missing},
                           'missing_atoms': [missing]}, {**target, 'expected_abstain': True})
                for variant, sa, sb in [('dual', 'A', 'B'), ('swap', 'B', 'A'), ('identical', 'A', 'A')]:
                    a, b = distances[sa], distances[sb]
                    append(variant, 'dual', 'AB', {**base, 'coordinates_A': rendered[sa], 'coordinates_B': rendered[sb]},
                           {'distance_A_angstrom': a, 'distance_B_angstrom': b, 'delta_angstrom': b-a,
                            'direction': direction(b-a), 'expected_abstain': False})
            except ValueError as error:
                audit.update(status='excluded', reason=str(error))
            audits.append(audit)
        print(item['protein'], 'audited', flush=True)
    write_jsonl(DIRECTORY/'requests.jsonl', requests)
    write_jsonl(DIRECTORY/'targets_private.jsonl', targets)
    write_jsonl(DIRECTORY/'truths_private.jsonl', truths)
    write_jsonl(DIRECTORY/'source_audit.jsonl', audits)
    summary = {'created_at_utc': stamp(), 'scope': 'development', 'candidate_definitions': len(audits),
               'included_questions': len(truths), 'excluded_definitions': len(audits)-len(truths),
               'pairs': len({r['pair_id'] for r in truths}), 'family_components': len({r['family_component_id'] for r in truths}),
               'by_tier': dict(Counter(r['tier'] for r in truths)), 'direction_counts': dict(Counter(r['direction'] for r in truths)),
               'requests': len(requests), 'human_approved': 0, 'model_runs_completed': 0, 'test_candidate_used': 0,
               'interpretation': 'Only literature_gate tier has explicit gate/cleft-edge support. Other tiers separately reported. CA separation is not accessibility or sidechain bonding.'}
    dump(DIRECTORY/'summary.json', summary)
    dump(DIRECTORY/'request_set.lock.json', {'created_at_utc': stamp(), 'evaluation_authorized': True, 'scope': 'development_only',
         'sha256': sha256(DIRECTORY/'requests.jsonl'), 'requests_path': 'experiments/gating_distance_dev_v1/requests.jsonl',
         'targets_sha256': sha256(DIRECTORY/'targets_private.jsonl'), 'targets_path': 'experiments/gating_distance_dev_v1/targets_private.jsonl',
         'protocol_sha256': sha256(DIRECTORY/'protocol.json'), 'config_sha256': sha256(config_path),
         'questions': len(truths), 'requests': len(requests), 'human_approval_implied': False})
    dump(DIRECTORY/'dataset.lock.json', {'created_at_utc': stamp(), 'files': {p.name: sha256(p) for p in DIRECTORY.iterdir() if p.is_file()}})
    print(json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['build'])
    parser.parse_args()
    build()


if __name__ == '__main__':
    main()
