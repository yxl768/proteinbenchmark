"""Freeze a smaller coordinate-only BSA control with exact surface support."""

from collections import defaultdict
import hashlib
import json

import numpy as np
from scipy.spatial import cKDTree

from conformation_grounding.io import dump, read_jsonl, sha256, write_jsonl
from evaluation.pocket_family_blind_20261115 import freeze
from bsa_panel import EXP, ROOT, original

OUT = ROOT / 'review/gap_closure_20261127/bsa_local'


def interface_support(chains, atomic_radii):
    positions = [np.array([atom['xyz'] for atom in chain]) for chain in chains]
    radii = [np.array([atomic_radii[atom['element']] + 1.4 for atom in chain]) for chain in chains]
    trees = [cKDTree(values) for values in positions]
    tolerance = 1e-8
    cutoff = max(max(values) for values in radii) * 2 + tolerance
    focal = [set(), set()]
    for i, neighbors in enumerate(trees[0].query_ball_tree(trees[1], cutoff)):
        for j in neighbors:
            if np.linalg.norm(positions[0][i] - positions[1][j]) <= radii[0][i] + radii[1][j] + tolerance:
                focal[0].add(i)
                focal[1].add(j)
    required = []
    for xyz, rs, tree, contacts in zip(positions, radii, trees, focal):
        keep = set(contacts)
        for i in contacts:
            neighbors = tree.query_ball_point(xyz[i], cutoff)
            keep.update(j for j in neighbors if np.linalg.norm(xyz[i] - xyz[j]) <= rs[i] + rs[j] + tolerance)
        required.append(keep)
    return required, [len(c) for c in focal]


def encode(states):
    xyz = np.asarray([a['xyz'] for chains in states.values() for chain in chains for a in chain])
    integer = np.max(np.abs(xyz - np.rint(1000 * xyz) / 1000)) < 1e-9
    data = {}
    for state, chains in states.items():
        data[state] = []
        for chain in chains:
            by_element = defaultdict(list)
            for atom in chain:
                point = [int(round(x * 1000)) for x in atom['xyz']] if integer else atom['xyz']
                by_element[atom['element']].append(point)
            data[state].append(dict(sorted(by_element.items())))
    return dict(units='milliangstrom' if integer else 'angstrom', states=data)


def decoded_areas(reference, data):
    factor = 0.001 if data['units'] == 'milliangstrom' else 1.0
    result = {}
    for state, chains in data['states'].items():
        atoms = [[dict(element=element, xyz=[x * factor for x in point])
                  for element, points in chain.items() for point in points] for chain in chains]
        result[state] = reference.surface(atoms, 960, independent=True)['bsa_total']
    return result


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    trial = ROOT / 'review/gap_closure_20261127'
    geometry = sorted((row for row in read_jsonl(trial / 'bsa/full_geometry_private.jsonl')
                       if row['status'] == 'geometry_completed'), key=lambda row: row['case'])
    geometry += read_jsonl(trial / 'bsa_siblings/chosen_private.jsonl')
    assert len(geometry) == 3
    reference = original()
    radii = reference.PLAN['surface']['radii_angstrom']
    note = ('The source structures have exactly corresponding complete protein chains. The two chain lists below retain every atom that could affect BSA_total. '
            'Atoms with no possible cross-chain inflated sphere intersection contribute zero, and every atom that can occlude a potentially buried surface is supplied. '
            'The same atom indices are retained in both states. In each state the lists are chain 1 then chain 2, and each element key contains its xyz triples. '
            'When the unit is milliangstrom, multiply coordinates by 0.001 before using the radii.\n')
    rule = reference.RULE.replace('Both complete protein chains have exactly the same sequences and atom correspondence in A and B. ', '')
    requests, targets, proof = [], [], []
    for index, row in enumerate(geometry, 1):
        atoms = row['coordinates']
        identity = lambda chain: [(a['pos'], a['name'], a['resname'], a['element']) for a in chain]
        assert [identity(c) for c in atoms['A']] == [identity(c) for c in atoms['B']]
        keep_a, focal_a = interface_support(atoms['A'], radii)
        keep_b, focal_b = interface_support(atoms['B'], radii)
        keep_indices = [sorted(indices_a | indices_b) for indices_a, indices_b in zip(keep_a, keep_b)]
        selected = {state: [[chain[i] for i in keep] for chain, keep in zip(chains, keep_indices)]
                    for state, chains in atoms.items()}
        shown = encode(selected)
        encoded = reference.compact(shown)
        area = decoded_areas(reference, json.loads(encoded))
        expected = {s: row['targets'][s]['bsa_total'] for s in ('A', 'B')}
        errors = {s: abs(area[s] - expected[s]) for s in ('A', 'B')}
        assert max(errors.values()) < 1e-7, (row['case'], area, expected)
        delta = expected['B'] - expected['A']
        qid = f'bsa_local_{index:02d}'
        rid = qid + '__local_atoms'
        prompt = rule + note + encoded
        metadata = dict(request_id=rid, question_id=qid, condition='local_atoms',
                        prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest())
        requests.append(metadata | dict(prompt=prompt))
        targets.append(metadata | dict(source_case=row['case'], entry_ids=row['entry_ids'],
                        target=dict(answer=reference.label(delta), area_A=expected['A'], area_B=expected['B'],
                                    delta_B_minus_A=delta, convention='BSA_total')))
        proof.append(dict(request_id=rid, sources=row['entry_ids'], source_case=row['case'],
                          retained_atoms_by_chain=list(map(len, keep_indices)),
                          complete_atoms_by_chain=list(map(len, atoms['A'])),
                          potentially_buried_atoms={'A': focal_a, 'B': focal_b},
                          from_reparsed_prompt=area, complete_coordinate_BSA=expected, absolute_error=errors))
        print(row['case'], list(map(len, keep_indices)), errors, flush=True)
    public = EXP / 'bsa_local_requests.jsonl'
    gold = OUT / 'targets_private.jsonl'
    write_jsonl(public, requests)
    write_jsonl(gold, targets)
    dump(OUT / 'geometry_equivalence.json', proof)
    freeze(EXP / 'bsa_local_protocol.json', dict(requests_sha256=sha256(public), targets_sha256=sha256(gold),
           proof_sha256=sha256(OUT / 'geometry_equivalence.json'), requests=len(requests),
           grouping='Three local-coordinate comparisons across the two added conservative groups, linked to the complete-coordinate panel.',
           input='Coordinates only. Same atom inventory across states, full BSA reconstructed to 1e-7 square Angstrom.',
           primary_full_inputs_preserved=True, no_output_based_selection=True))


if __name__ == '__main__':
    main()
