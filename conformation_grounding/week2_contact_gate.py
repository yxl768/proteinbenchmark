"""Versioned Week-2 contact/gate truth audit, independent of frozen generators.

Primary: Bio.PDB MMCIF2Dict + NumPy norm/mean + explicit Boolean table.
Verifier: Gemmi Structure + scalar math.fsum/hypot + branch-based labels.
Neither route calls geometry.change_label, gating.direction, or solve_prompt.
Only the 30 original development pairs and seven strict Week-1 gates are read.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import math
from collections import Counter, defaultdict
from pathlib import Path

import Bio
import gemmi
import numpy as np
from Bio.PDB.MMCIF2Dict import MMCIF2Dict

from .io import ROOT, dump, load, read_jsonl, sha256, stamp, write_jsonl

OUT = ROOT / 'review/week2_20261025/contact_gate'
CONTACT = {'cutoff_angstrom': 8., 'clear_contact_max_angstrom': 7.,
           'clear_noncontact_min_angstrom': 9., 'stable_delta_max_angstrom': .5,
           'minimum_sequence_separation': 6, 'hard_negative_max_angstrom': 14.}
GATE_BAND = .5
TOLERANCE = 1e-6


def number(value, nonnegative=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError('nonfinite_or_nonnumeric_value')
    if nonnegative and value < 0:
        raise ValueError('negative_distance_or_threshold')
    return float(value)


def primary_contact(a, b, config=CONTACT):
    """Mathematical d<8 label plus separate clear-subset eligibility."""
    a, b = number(a, True), number(b, True)
    cut, low, high = (number(config[k], True) for k in
                      ('cutoff_angstrom', 'clear_contact_max_angstrom', 'clear_noncontact_min_angstrom'))
    if not low < cut < high:
        raise ValueError('invalid_contact_buffer')
    state_a, state_b = a < cut, b < cut
    change = {(False, False): 'absent', (False, True): 'gained',
              (True, False): 'lost', (True, True): 'retained'}[(state_a, state_b)]
    clear = all(d <= low or d >= high for d in (a, b))
    return {'contact_A': state_a, 'contact_B': state_b, 'change': change,
            'delta_angstrom': b-a, 'clear_subset': clear,
            'quarantine_reason': None if clear else 'contact_threshold_buffer'}


def verifier_contact(a, b):
    """Separate fixed-protocol verifier; no call to the primary label function."""
    for distance in (a, b):
        if isinstance(distance, bool) or not isinstance(distance, (int, float)):
            raise ValueError('invalid_distance')
        if not math.isfinite(distance) or distance < 0:
            raise ValueError('invalid_distance')
    if a >= 8:
        label = 'gained' if b < 8 else 'absent'
    elif b >= 8:
        label = 'lost'
    else:
        label = 'retained'
    ambiguous = (7 < a < 9) or (7 < b < 9)
    return {'contact_A': a < 8, 'contact_B': b < 8, 'change': label,
            'delta_angstrom': b-a, 'clear_subset': not ambiguous,
            'quarantine_reason': 'contact_threshold_buffer' if ambiguous else None}


def primary_gate(a, b, band=GATE_BAND):
    a, b, band = number(a, True), number(b, True), number(band, True)
    delta = b-a
    # Equality belongs to the stable interval, without implicit epsilon widening.
    label = 'stable' if abs(delta) <= band else ('increased' if delta > 0 else 'decreased')
    return {'delta_angstrom': delta, 'direction': label, 'stable_band_angstrom': band}


def verifier_gate(a, b, band=.5):
    for value in (a, b, band):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError('invalid_scalar')
        if value < 0 or not math.isfinite(value):
            raise ValueError('invalid_scalar')
    diff = b-a
    if diff > band:
        label = 'increased'
    elif diff < -band:
        label = 'decreased'
    else:
        label = 'stable'
    return {'delta_angstrom': diff, 'direction': label, 'stable_band_angstrom': band}


def validate_query(groups):
    if not isinstance(groups, (list, tuple)) or len(groups) != 2:
        raise ValueError('two_groups_required')
    for group in groups:
        if not isinstance(group, (list, tuple)) or not group:
            raise ValueError('nonempty_groups_required')
        if any(isinstance(key, bool) or not isinstance(key, (str, int)) for key in group):
            raise ValueError('invalid_atom_identifier')
        if len(set(group)) != len(group):
            raise ValueError('duplicate_atom_identifier')
    if set(groups[0]) & set(groups[1]):
        raise ValueError('overlapping_groups')


def primary_distance(coordinates, groups):
    validate_query(groups)
    if not isinstance(coordinates, dict):
        raise ValueError('coordinates_must_be_mapping')
    centers = []
    for group in groups:
        points = []
        for key in group:
            if key not in coordinates:
                raise ValueError('missing_required_atom')
            point = coordinates[key]
            if not isinstance(point, (list, tuple, np.ndarray)) or len(point) != 3:
                raise ValueError('invalid_coordinate_shape')
            points.append([number(float(v) if isinstance(v, np.floating) else v) for v in point])
        centers.append(np.mean(np.asarray(points, dtype=float), axis=0))
    with np.errstate(over='ignore', invalid='ignore'):
        distance = float(np.linalg.norm(centers[1]-centers[0]))
    return number(distance, True)


def verifier_distance(coordinates, groups):
    # Validation and geometry intentionally independent of primary_distance.
    if len(groups) != 2 or not groups[0] or not groups[1]:
        raise ValueError('invalid_groups')
    if set(groups[0]) & set(groups[1]) or any(len(set(g)) != len(g) for g in groups):
        raise ValueError('ambiguous_groups')
    centers = []
    for group in groups:
        entries = []
        for key in group:
            if key not in coordinates:
                raise ValueError('required_atom_absent')
            point = coordinates[key]
            if len(point) != 3 or any(isinstance(v, bool) or not math.isfinite(v) for v in point):
                raise ValueError('invalid_xyz')
            entries.append(point)
        centers.append(tuple(math.fsum(float(p[axis])/len(entries) for p in entries) for axis in range(3)))
    distance = math.hypot(*(x-y for x, y in zip(*centers)))
    if not math.isfinite(distance):
        raise ValueError('nonfinite_distance')
    return distance


def solve_v2(payload):
    """Fail-closed input-only deterministic reference, never reads truth/files.

Task is contact or gate; coordinates_A/B, groups and explicit unit angstrom
are required. Contact groups must be singletons. No sequence/apo/holo labels
are interpreted as geometry, and invalid numeric facts are rejected.
"""
    result = {'abstain': True, 'reason': None, 'distance_A_angstrom': None,
              'distance_B_angstrom': None, 'delta_angstrom': None, 'label': None}
    try:
        if not isinstance(payload, dict):
            raise ValueError('payload_must_be_mapping')
        if payload.get('unit') != 'angstrom':
            raise ValueError('explicit_angstrom_unit_required')
        task = payload.get('task')
        if task not in ('contact', 'gate'):
            raise ValueError('unsupported_task')
        groups = payload.get('groups')
        validate_query(groups)
        if task == 'contact' and any(len(g) != 1 for g in groups):
            raise ValueError('contact_requires_singleton_CA_groups')
        distances = {}
        for state in ('A', 'B'):
            key = 'distance_fact_'+state+'_angstrom'
            if key in payload:
                distances[state] = number(payload[key], True)
            else:
                distances[state] = primary_distance(payload.get('coordinates_'+state, {}), groups)
        a, b = distances['A'], distances['B']
        if task == 'contact':
            label = primary_contact(a, b)
            if not label['clear_subset']:
                raise ValueError('contact_threshold_buffer')
            value = label['change']
        else:
            label = primary_gate(a, b, payload.get('stable_band_angstrom', .5))
            value = label['direction']
        result.update(abstain=False, distance_A_angstrom=a, distance_B_angstrom=b,
                      delta_angstrom=b-a, label=value)
    except (ValueError, TypeError, OverflowError) as error:
        result['reason'] = str(error)
    return result


def read_primary(path, auth_chain, label_chain):
    """Fresh Bio.PDB raw-table parser with explicit label_seq and atom-site IDs."""
    doc = MMCIF2Dict(str(path))
    def col(name, default='?'):
        value = doc.get('_atom_site.'+name)
        return value if isinstance(value, list) else [value if value is not None else default]*size
    size = len(doc['_atom_site.id'])
    names = ['id', 'auth_asym_id', 'label_asym_id', 'label_seq_id', 'label_atom_id',
             'label_alt_id', 'occupancy', 'pdbx_PDB_model_num', 'label_comp_id', 'label_entity_id',
             'auth_seq_id', 'pdbx_PDB_ins_code', 'Cartn_x', 'Cartn_y', 'Cartn_z']
    fields = {name: col(name, '1' if name == 'pdbx_PDB_model_num' else '?') for name in names}
    candidates = defaultdict(list)
    for i in range(size):
        if fields['auth_asym_id'][i] != auth_chain or fields['label_asym_id'][i] != label_chain:
            continue
        if fields['pdbx_PDB_model_num'][i] != '1' or fields['label_atom_id'][i] != 'CA':
            continue
        position = fields['label_seq_id'][i]
        if not position.isdigit():
            continue
        candidates[int(position)].append({k: fields[k][i] for k in names})
    coords, mappings, exclusions = {}, {}, {}
    for position, rows in candidates.items():
        if len(rows) != 1 or rows[0]['label_alt_id'] not in ('.', '?'):
            exclusions[position] = 'ambiguous_or_alternate_CA'
            continue
        row = rows[0]
        try:
            occupancy = number(float(row['occupancy']), True)
            if occupancy <= 0 or occupancy > 1:
                raise ValueError('invalid_occupancy')
            xyz = [number(float(row['Cartn_'+axis])) for axis in 'xyz']
        except ValueError as error:
            exclusions[position] = str(error)
            continue
        coords[position] = xyz
        mappings[position] = {'atom_site_id': row['id'], 'position': position, 'auth_chain': auth_chain,
                              'label_chain': label_chain, 'auth_seq_id': row['auth_seq_id'],
                              'insertion_code': row['pdbx_PDB_ins_code'], 'residue_name': row['label_comp_id'],
                              'occupancy': occupancy, 'entity_id': row['label_entity_id']}
    entities = {m['entity_id'] for m in mappings.values()}
    if len(entities) != 1:
        raise ValueError('primary_polymer_entity_not_unique')
    entity = next(iter(entities))
    sequence = {}
    for e, num, mon in zip(doc['_entity_poly_seq.entity_id'], doc['_entity_poly_seq.num'], doc['_entity_poly_seq.mon_id']):
        if e == entity:
            if int(num) in sequence:
                raise ValueError('primary_microheterogeneous_sequence')
            sequence[int(num)] = mon
    if sorted(sequence) != list(range(1, len(sequence)+1)):
        raise ValueError('primary_incomplete_sequence_metadata')
    chemical = [sequence[p] for p in sorted(sequence)]
    for p, m in mappings.items():
        if p not in sequence or sequence[p] != m['residue_name']:
            raise ValueError('primary_sequence_coordinate_mismatch')
    return {'coords': coords, 'mapping': mappings, 'chemical_sequence': chemical, 'excluded': exclusions}


def read_verifier(path, auth_chain, label_chain):
    """Gemmi object-model parser, never consumes the primary's mappings."""
    structure = gemmi.read_structure(str(path))
    models = [model for model in structure if model.num == 1]
    if len(models) != 1:
        raise ValueError('verifier_model_1_not_unique')
    candidates, entity_ids = defaultdict(list), set()
    for chain in models[0]:
        if chain.name != auth_chain:
            continue
        for residue in chain:
            if residue.subchain != label_chain or residue.label_seq is None:
                continue
            entity_ids.add(residue.entity_id)
            for atom in residue:
                if atom.name == 'CA':
                    candidates[residue.label_seq].append((residue, atom))
    if len(entity_ids) != 1:
        raise ValueError('verifier_polymer_entity_not_unique')
    entity_id = next(iter(entity_ids))
    entities = [entity for entity in structure.entities if entity.name == entity_id]
    if len(entities) != 1 or not entities[0].full_sequence:
        raise ValueError('verifier_full_sequence_unavailable')
    chemical = list(entities[0].full_sequence)
    coords, mappings, exclusions = {}, {}, {}
    for position, entries in candidates.items():
        if len(entries) != 1 or entries[0][1].has_altloc():
            exclusions[position] = 'ambiguous_or_alternate_CA'
            continue
        residue, atom = entries[0]
        values = (atom.pos.x, atom.pos.y, atom.pos.z)
        if not 0 < atom.occ <= 1 or not math.isfinite(atom.occ) or not all(math.isfinite(v) for v in values):
            exclusions[position] = 'invalid_coordinate_or_occupancy'
            continue
        if not 1 <= position <= len(chemical) or chemical[position-1] != residue.name:
            raise ValueError('verifier_sequence_coordinate_mismatch')
        coords[position] = values
        mappings[position] = {'atom_site_id': str(atom.serial), 'position': position, 'auth_chain': auth_chain,
                              'label_chain': residue.subchain, 'auth_seq_id': str(residue.seqid.num),
                              'insertion_code': residue.seqid.icode.strip() or '?', 'residue_name': residue.name,
                              'occupancy': float(atom.occ), 'entity_id': entity_id}
    return {'coords': coords, 'mapping': mappings, 'chemical_sequence': chemical, 'excluded': exclusions}


def rigid_transform(coords, seed):
    rng = np.random.default_rng(seed)
    rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(rotation) < 0:
        rotation[:, 0] *= -1
    translation = rng.uniform(-100, 100, 3)
    return {key: (rotation @ np.asarray(point)+translation).tolist() for key, point in coords.items()}


def control_cases(qid, task, a, b, groups):
    payload = {'task': task, 'unit': 'angstrom', 'coordinates_A': a, 'coordinates_B': b,
               'groups': groups, 'stable_band_angstrom': .5}
    expected = solve_v2(payload)
    assert not expected['abstain'], (qid, expected)
    rows = []
    def evaluate(name, candidate, expected_label=None, expected_distances=None, abstain=False):
        result = solve_v2(candidate)
        passed = result['abstain'] == abstain
        if not abstain:
            passed = passed and result['label'] == expected_label
            passed = passed and max(abs(result['distance_'+s+'_angstrom']-expected_distances[k])
                                    for k, s in enumerate(('A', 'B'))) < TOLERANCE
        else:
            passed = passed and all(result[k] is None for k in
                ('distance_A_angstrom', 'distance_B_angstrom', 'delta_angstrom', 'label'))
        rows.append({'question_id': qid, 'control': name, 'passed': passed,
                     'expected_abstain': abstain, 'expected_label': expected_label,
                     'actual': result})
    distances = (expected['distance_A_angstrom'], expected['distance_B_angstrom'])
    for seed in (20261025, 7, 103):
        evaluate('proper_SE3_'+str(seed), {**payload, 'coordinates_A': rigid_transform(a, seed),
                 'coordinates_B': rigid_transform(b, seed+1)}, expected['label'], distances)
    reverse = {'gained': 'lost', 'lost': 'gained', 'retained': 'retained', 'absent': 'absent',
               'increased': 'decreased', 'decreased': 'increased', 'stable': 'stable'}
    evaluate('swap_states', {**payload, 'coordinates_A': b, 'coordinates_B': a}, reverse[expected['label']], distances[::-1])
    for state, coords, distance in (('A', a, distances[0]), ('B', b, distances[1])):
        same_label = 'stable' if task == 'gate' else ('retained' if distance < 8 else 'absent')
        evaluate('identical_'+state, {**payload, 'coordinates_A': coords, 'coordinates_B': coords}, same_label, (distance, distance))
    evaluate('swap_groups', {**payload, 'groups': groups[::-1]}, expected['label'], distances)
    renamed = {key: 'anon_'+str(index*17+9) for index, key in enumerate(a)}
    evaluate('anonymous_atom_renaming', {**payload, 'coordinates_A': {renamed[k]: v for k, v in a.items()},
             'coordinates_B': {renamed[k]: v for k, v in b.items()},
             'groups': [[renamed[k] for k in g] for g in groups]}, expected['label'], distances)
    evaluate('accurate_distance_facts', {**payload, 'coordinates_A': {}, 'coordinates_B': {},
             'distance_fact_A_angstrom': distances[0], 'distance_fact_B_angstrom': distances[1]}, expected['label'], distances)
    evaluate('sequence_only', {**payload, 'coordinates_A': {}, 'coordinates_B': {}, 'sequence': 'IGNORED'}, abstain=True)
    for state in ('A', 'B'):
        for key in [k for g in groups for k in g]:
            candidate = copy.deepcopy(payload)
            del candidate['coordinates_'+state][key]
            evaluate('missing_'+state+'_'+str(key), candidate, abstain=True)
    for name, value in [('nan', float('nan')), ('positive_infinity', float('inf')), ('bool', True)]:
        candidate = copy.deepcopy(payload)
        candidate['coordinates_A'][groups[0][0]][0] = value
        evaluate('invalid_coordinate_'+name, candidate, abstain=True)
        candidate = {**payload, 'distance_fact_A_angstrom': value}
        evaluate('invalid_fact_'+name, candidate, abstain=True)
    evaluate('negative_distance_fact', {**payload, 'distance_fact_A_angstrom': -1}, abstain=True)
    evaluate('wrong_unit_nm', {**payload, 'unit': 'nm'}, abstain=True)
    evaluate('unknown_unit', {k:v for k,v in payload.items() if k != 'unit'}, abstain=True)
    return rows


def edge_case_evidence():
    """Explicit threshold, malformed input and centroid regression evidence."""
    rows = []
    for a, b, label, clear in [(7., 9., 'lost', True), (9., 7., 'gained', True),
                               (8., 8., 'absent', False), (7.0000001, 9., 'lost', False),
                               (7., 8.9999999, 'lost', False), (7., 7., 'retained', True),
                               (9., 9., 'absent', True)]:
        p, v = primary_contact(a, b), verifier_contact(a, b)
        rows.append({'case': f'contact_boundary_{a}_{b}', 'passed': p == v and p['change'] == label and p['clear_subset'] == clear,
                     'expected_change': label, 'expected_clear': clear, 'primary': p, 'independent': v})
    for a, b, expected in [(0., .5, 'stable'), (.5, 0., 'stable'),
                           (0., math.nextafter(.5, 1.), 'increased'),
                           (math.nextafter(.5, 1.), 0., 'decreased'), (12., 12., 'stable')]:
        p, v = primary_gate(a, b), verifier_gate(a, b)
        rows.append({'case': f'gate_boundary_{a}_{b}', 'passed': p == v and p['direction'] == expected,
                     'expected_direction': expected, 'primary': p, 'independent': v})
    coords = {'a': [0., 0., 0.], 'b': [2., 0., 0.], 'c': [1., 3., 0.]}
    groups = [['a', 'b'], ['c']]
    p, v = primary_distance(coords, groups), verifier_distance(coords, groups)
    rows.append({'case': 'centroid_not_average_pairwise_distance', 'passed': p == v == 3.,
                 'primary': p, 'independent': v, 'expected': 3.})
    base = {'task': 'gate', 'unit': 'angstrom', 'groups': [['a'], ['c']],
            'coordinates_A': coords, 'coordinates_B': coords}
    for name, candidate in [
        ('empty_group', {**base, 'groups': [[], ['c']]}),
        ('duplicate_atom', {**base, 'groups': [['a', 'a'], ['c']]}),
        ('overlap_groups', {**base, 'groups': [['a'], ['a']]}),
        ('negative_band', {**base, 'stable_band_angstrom': -.5}),
        ('nan_band', {**base, 'stable_band_angstrom': float('nan')}),
        ('unknown_protocol', {**base, 'task': 'pocket_open'}),
        ('invalid_shape', {**base, 'coordinates_A': {'a': [1, 2], 'c': [0, 0, 0]}}),
        ('overflow_distance', {**base, 'coordinates_A': {'a': [1e308, 0, 0], 'c': [-1e308, 0, 0]}}),
    ]:
        result = solve_v2(candidate)
        rows.append({'case': name, 'passed': result['abstain'] and result['label'] is None, 'actual': result})
    assert all(r['passed'] for r in rows)
    return rows


def run(output=OUT):
    if not __debug__:
        raise ValueError('optimized_python_disabled_for_assertion_based_audit')
    output = Path(output).resolve()
    if not output.is_relative_to(ROOT/'review'):
        raise ValueError('output_must_be_under_review')
    if (output/'manifest.lock.json').exists():
        raise ValueError('versioned_output_already_locked')
    output.mkdir(parents=True, exist_ok=True)
    inputs = {}
    def protect(path, digest=None):
        path = Path(path)
        actual = sha256(path)
        if digest is not None and actual != digest:
            raise ValueError('frozen_input_changed: '+str(path))
        inputs[path.relative_to(ROOT).as_posix()] = actual
        return path
    for directory, name in [('runs/pilot_v1', 'dataset.lock.json'),
                            ('review/week1_ai_review_20261023', 'review.lock.json'),
                            ('experiments/week1_gating_followup_20261023', 'dataset.lock.json')]:
        lock = load(protect(ROOT/directory/name))
        base = ROOT if directory == 'runs/pilot_v1' else ROOT/directory
        for relative, digest in lock['files'].items():
            protect(base/relative, digest)
    split = read_jsonl(protect(ROOT/'splits/family_holdout_v2/split_manifest.jsonl'))
    test_pdb = {p for item in split if item['split'] == 'test_candidate' for p in item['pdb_ids']}
    test_sequences = {item['sequence_group_id'] for item in split if item['split'] == 'test_candidate'}
    entries = read_jsonl(protect(ROOT/'data_manifest/pilot_manifest.jsonl'))
    frozen = read_jsonl(protect(ROOT/'labels_private/pilot_labels.jsonl'))
    recommended = load(protect(ROOT/'review/week1_ai_review_20261023/recommended_development_index.json'))
    quality = {r['question_id']: r for r in read_jsonl(protect(ROOT/'review/week1_quality_followup_20261023/question_quality.jsonl'))}
    assert set(recommended['question_ids']) == {q for q, r in quality.items() if r['endpoint_high_confidence_operational']}
    protocol = {'created_at_utc': stamp(), 'scope': 'development_only', 'contact': CONTACT,
                'gate_stable_band_angstrom': .5, 'numeric_agreement_tolerance_angstrom': TOLERANCE,
                'coordinate_unit': 'angstrom', 'model': 'deposited_model_1',
                'parser_A': 'Bio.PDB.MMCIF2Dict raw atom rows', 'parser_B': 'Gemmi Structure object model',
                'algorithm_A': 'NumPy mean/norm + Boolean table / absolute-delta interval',
                'algorithm_B': 'math.fsum/hypot + separate explicit branch labels',
                'contact_clear_buffer': '7<d<9 is quarantined; d=8 is noncontact mathematically but not clear',
                'gate_boundary': '[-0.5,+0.5] inclusive is stable; no biological open/closed label',
                'invalid_input_policy': 'missing, alternate, zero occupancy, nonfinite, invalid unit => abstain; no interpolation',
                'quality_default': 'use existing AI recommendation 325/327; no frozen truth rewritten',
                'known_legacy_gap': 'gating.direction(NaN) returns stable; single distance facts had no finite/nonnegative validation; addressed only by new solve_v2',
                'versions': {'numpy': np.__version__, 'biopython': Bio.__version__, 'gemmi': gemmi.__version__},
                'formal_test_authorized': False, 'test_candidate_geometry_read': 0}
    dump(output/'protocol.json', protocol)
    parsed_cache, parser_rows = {}, []
    def read_both(path, digest, auth, label):
        key = (str(path), auth, label)
        if key in parsed_cache:
            return parsed_cache[key]
        protect(path, digest)
        primary, verifier = read_primary(path, auth, label), read_verifier(path, auth, label)
        if primary['chemical_sequence'] != verifier['chemical_sequence']:
            raise ValueError('independent_sequence_disagreement')
        if set(primary['coords']) != set(verifier['coords']):
            raise ValueError('independent_usable_CA_disagreement')
        for position in primary['coords']:
            pm, vm = primary['mapping'][position], verifier['mapping'][position]
            for field in ('atom_site_id', 'position', 'auth_chain', 'label_chain', 'auth_seq_id', 'residue_name', 'entity_id'):
                if pm[field] != vm[field]:
                    raise ValueError('independent_mapping_disagreement:'+field)
            if pm['insertion_code'].strip('.? ') != vm['insertion_code'].strip('.? '):
                raise ValueError('independent_insertion_code_disagreement')
            if abs(pm['occupancy']-vm['occupancy']) > 1e-6:
                raise ValueError('independent_occupancy_disagreement')
        maximum = max(max(abs(x-y) for x,y in zip(primary['coords'][p], verifier['coords'][p])) for p in primary['coords'])
        if maximum > TOLERANCE:
            raise ValueError('independent_coordinate_disagreement')
        parser_rows.append({'path': path.relative_to(ROOT).as_posix(), 'sha256': digest, 'auth_chain': auth,
                            'label_chain': label, 'usable_CA_count': len(primary['coords']),
                            'full_sequence_residues': len(primary['chemical_sequence']),
                            'max_coordinate_difference_angstrom': maximum, 'status': 'pass',
                            'primary_excluded_positions': primary['excluded'], 'verifier_excluded_positions': verifier['excluded']})
        parsed_cache[key] = primary, verifier
        return primary, verifier
    evidence, controls = [], []
    labels = defaultdict(list)
    for item in frozen:
        labels[item['pair_id']].append(item)
    for entry in entries:
        owner = next(r for r in split if r['dataset_root'] == '.' and r['pair_id'] == entry['pair_id'])
        assert owner['split'] == 'development' and entry['sequence_group_id'] not in test_sequences
        pairs = {}
        for state in ('A', 'B'):
            path = ROOT/entry['raw_'+state]
            assert path.stem.upper() not in test_pdb
            metadata = entry['metadata_'+state]
            pairs[state] = read_both(path, entry['raw_sha256_'+state], metadata['auth_chain'], metadata['label_chain'])
        assert pairs['A'][0]['chemical_sequence'] == pairs['B'][0]['chemical_sequence']
        for frozen_row in labels[entry['pair_id']]:
            qid = frozen_row['question_id']
            groups = [[p] for p in frozen_row['residues']]
            distance = {s: primary_distance(pairs[s][0]['coords'], groups) for s in ('A', 'B')}
            independent = {s: verifier_distance(pairs[s][1]['coords'], groups) for s in ('A', 'B')}
            first, second = primary_contact(**{'a': distance['A'], 'b': distance['B']}), verifier_contact(independent['A'], independent['B'])
            mismatch = max(abs(distance[s]-independent[s]) for s in ('A', 'B'))
            frozen_error = max(abs(distance[s]-frozen_row['distance_'+s+'_angstrom']) for s in ('A', 'B'))
            assert mismatch < TOLERANCE and frozen_error < TOLERANCE
            assert all(first[k] == second[k] for k in ('change', 'contact_A', 'contact_B', 'clear_subset'))
            assert first['change'] == frozen_row['change'] and first['clear_subset']
            assert first['contact_A'] == frozen_row['contact_A'] and first['contact_B'] == frozen_row['contact_B']
            assert abs(first['delta_angstrom']-frozen_row['delta_distance_angstrom']) < TOLERANCE
            assert groups[1][0]-groups[0][0] >= CONTACT['minimum_sequence_separation']
            if first['change'] in ('retained', 'absent'):
                assert abs(first['delta_angstrom']) <= CONTACT['stable_delta_max_angstrom']
            if first['change'] == 'absent':
                assert max(distance.values()) <= CONTACT['hard_negative_max_angstrom']
            coords = {s: {p: list(pairs[s][0]['coords'][p]) for g in groups for p in g} for s in ('A', 'B')}
            controls.extend(control_cases(qid, 'contact', coords['A'], coords['B'], groups))
            evidence.append({'question_id': qid, 'pair_id': entry['pair_id'], 'task': 'contact', 'groups': groups,
                'raw_sources': {s: {'path': entry['raw_'+s], 'sha256': entry['raw_sha256_'+s]} for s in ('A', 'B')},
                'atom_mappings': {s: [pairs[s][0]['mapping'][p] for g in groups for p in g] for s in ('A', 'B')},
                'primary_distances': distance, 'independent_distances': independent, 'primary_labels': first,
                'independent_labels': second, 'max_independent_error_angstrom': mismatch,
                'max_frozen_error_angstrom': frozen_error, 'quality_recommended': qid in recommended['question_ids'],
                'quality_restrictions': recommended['pair_restrictions'][entry['pair_id']] if 'pair_restrictions' in recommended else None,
                'endpoint_flags': quality[qid]['endpoint_flags'], 'status': 'pass'})
        print('contact', entry['pair_id'], flush=True)
    gate_root = ROOT/'experiments/week1_gating_followup_20261023'
    gate_structures = {r['pdb_id']: r for r in read_jsonl(gate_root/'structures.jsonl') if r['status'] == 'parsed'}
    gates = [r for r in read_jsonl(gate_root/'truths_private.jsonl') if r['chemistry_tier'] == 'strict_literature_gate_geometry']
    assert len(gates) == 7
    source_audit = read_jsonl(gate_root/'source_audit.jsonl')
    assert Counter(r['status'] for r in source_audit) == {'included_strict': 7, 'excluded': 16, 'conditional_geometry_only': 3}
    admission = [{'question_id': r['question_id'], 'registry': 'week1_followup_26_definitions',
                  'source_status': r['status'], 'chemistry_tier': r['chemistry_tier'],
                  'admitted_week2_strict_gate': r['status'] == 'included_strict',
                  'reason': r.get('reason') or (None if r['status'] == 'included_strict' else r['chemistry_tier']),
                  'raw_source_record': 'experiments/week1_gating_followup_20261023/source_audit.jsonl'} for r in source_audit]
    old_gates = read_jsonl(protect(ROOT/'experiments/gating_distance_dev_v1/truths_private.jsonl'))
    for r in old_gates:
        if r['question_id'].startswith('gate_v1:moda_'):
            reason = 'excluded_apo_bound_surface_lysine_methylation_preparation_mismatch'
        elif r['question_id'] == 'gate_v1:potf_proximal_gate':
            reason = 'same_measurement_represented_once_by_week1_strict_6YEB_6YED'
        else:
            reason = 'not_strict_gate_definition_tier:'+r['tier']
        admission.append({'question_id': r['question_id'], 'registry': 'legacy_gate_dev_v1_18_questions',
                          'source_tier': r['tier'], 'admitted_week2_strict_gate': False, 'reason': reason,
                          'raw_source_record': 'experiments/gating_distance_dev_v1/truths_private.jsonl'})
    assert not any(r['source'] == 'moda' and r['status'] == 'included_strict' for r in source_audit)
    for item in gates:
        pairs = {}
        for state in ('A', 'B'):
            pdb = item['pdb_'+state]
            assert pdb not in test_pdb and item['sequence_sha256'] not in test_sequences
            record = gate_structures[pdb]
            pairs[state] = read_both(ROOT/record['path'], record['sha256'], record['metadata']['auth_chain'], record['metadata']['label_chain'])
        assert pairs['A'][0]['chemical_sequence'] == pairs['B'][0]['chemical_sequence']
        groups = item['measurement']['groups_positions']
        for state in ('A', 'B'):
            expected_mapping = {m['canonical_position']:m for m in item['measurement']['mapping_'+state]}
            for p in [p for g in groups for p in g]:
                for field in ('auth_chain', 'auth_seq_id', 'residue_name'):
                    assert pairs[state][0]['mapping'][p][field] == expected_mapping[p][field]
                assert pairs[state][0]['mapping'][p]['occupancy'] == 1
        distances = {s: primary_distance(pairs[s][0]['coords'], groups) for s in ('A', 'B')}
        independent = {s: verifier_distance(pairs[s][1]['coords'], groups) for s in ('A', 'B')}
        first, second = primary_gate(distances['A'], distances['B']), verifier_gate(independent['A'], independent['B'])
        error = max(abs(distances[s]-independent[s]) for s in ('A', 'B'))
        frozen_error = max(abs(distances[s]-item['measurement']['distances'][s]) for s in ('A', 'B'))
        assert error < TOLERANCE and frozen_error < TOLERANCE
        assert first['direction'] == second['direction'] == item['measurement']['direction']
        coords = {s: {p: list(pairs[s][0]['coords'][p]) for g in groups for p in g} for s in ('A', 'B')}
        controls.extend(control_cases(item['question_id'], 'gate', coords['A'], coords['B'], groups))
        sensitivity = {str(band): primary_gate(distances['A'], distances['B'], band)['direction'] for band in (.25, .5, 1.)}
        evidence.append({'question_id': item['question_id'], 'task': 'gate', 'groups': groups,
            'raw_sources': {s: {'path': gate_structures[item['pdb_'+s]]['path'], 'sha256': gate_structures[item['pdb_'+s]]['sha256']} for s in ('A', 'B')},
            'atom_mappings': {s: [pairs[s][0]['mapping'][p] for g in groups for p in g] for s in ('A', 'B')},
            'primary_distances': distances, 'independent_distances': independent, 'primary_labels': first,
            'independent_labels': second, 'max_independent_error_angstrom': error,
            'max_frozen_error_angstrom': frozen_error, 'stable_band_sensitivity': sensitivity,
            'existing_PDB_pair': item['existing_PDB_pair'], 'source_doi': item['source_doi'],
            'development_family_component_id': item['development_family_component_id'], 'status': 'pass'})
    assert len(evidence) == 334 and all(r['passed'] for r in controls)
    recommend = [r for r in evidence if r['task'] == 'contact' and r['quality_recommended']]
    assert len(recommend) == 325
    pair_categories = defaultdict(set)
    for r in recommend:
        pair_categories[r['pair_id']].add(r['primary_labels']['change'])
    assert len(pair_categories) == 30
    assert all(categories & {'gained', 'lost'} and categories & {'retained', 'absent'} for categories in pair_categories.values())
    for relative, expected in inputs.items():
        assert sha256(ROOT/relative) == expected, relative
    write_jsonl(output/'labels_and_independent_evidence.jsonl', evidence)
    write_jsonl(output/'deterministic_controls.jsonl', controls)
    write_jsonl(output/'parser_evidence.jsonl', parser_rows)
    write_jsonl(output/'gate_admission_registry.jsonl', admission)
    edge_cases = edge_case_evidence()
    write_jsonl(output/'edge_case_evidence.jsonl', edge_cases)
    dump(output/'source_inputs.sha256.json', inputs)
    dump(output/'recommended_contact_index.json', {**recommended, 'week2_recomputation': 'all_325_passed',
          'source_index_sha256': sha256(ROOT/'review/week1_ai_review_20261023/recommended_development_index.json')})
    summary = {'created_at_utc': stamp(), 'status': 'pass', 'contact_pairs': 30, 'contact_questions_recomputed': 327,
               'contact_recommended_questions': 325, 'recommended_pairs_with_changed_and_stable': 30,
               'contact_label_counts': dict(Counter(r['primary_labels']['change'] for r in evidence if r['task']=='contact')),
               'quality_excluded_questions': recommended['excluded_questions'], 'strict_gate_questions_recomputed': 7,
               'strict_gate_PDB_pairs': len({(r['pdb_A'], r['pdb_B']) for r in gates}),
               'strict_gate_new_questions': sum(not r['existing_PDB_pair'] for r in gates),
               'strict_gate_family_components': len({r['development_family_component_id'] for r in gates}),
               'strict_gate_direction_counts': dict(Counter(r['primary_labels']['direction'] for r in evidence if r['task']=='gate')),
               'gate_band_sensitive_questions': [r['question_id'] for r in evidence if r['task']=='gate' and len(set(r['stable_band_sensitivity'].values())) > 1],
               'independent_parser_chain_states': len(parser_rows), 'numeric_and_label_mismatches': 0,
               'maximum_independent_error_angstrom': max(r['max_independent_error_angstrom'] for r in evidence),
               'maximum_frozen_label_error_angstrom': max(r['max_frozen_error_angstrom'] for r in evidence),
               'deterministic_controls': len(controls), 'deterministic_controls_failed': sum(not r['passed'] for r in controls),
               'validated': len(evidence), 'controls_passed': sum(r['passed'] for r in controls), 'all_verified': True,
               'edge_cases_passed': len(edge_cases), 'gate_candidate_registry_statuses': dict(Counter(r['status'] for r in source_audit)),
               'legacy_gate_questions_explicitly_routed': len(old_gates), 'ModA_strict_gate_admitted': 0,
               'original_inputs_unchanged': len(inputs), 'formal_test_authorized': False,
               'test_candidate_geometry_read': 0, 'human_approvals_added': 0, 'model_runs_added': 0,
               'limitations': ['CA metric only; no heavy-atom contacts, accessibility, volume or biological opening inferred.',
                              'All strict gates belong to one existing PotF family; no family-generalization claim.',
                              'Independent parsing/arithmetic does not verify electron density or biological representativeness.',
                              'Existing AI per-pair restrictions remain; two low-occupancy questions kept only in full frozen audit.',
                              'Gate sensitivity bands .25/.5/1.0 are development diagnostics, not universal biological thresholds.']}
    dump(output/'summary.json', summary)
    dump(output/'manifest.lock.json', {'created_at_utc': stamp(), 'script_sha256': sha256(Path(__file__)),
         'files': {p.name: sha256(p) for p in sorted(output.iterdir()) if p.is_file() and p.name != 'manifest.lock.json'}})
    print(summary, flush=True)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', '--out', default=str(OUT))
    run(parser.parse_args().output)
