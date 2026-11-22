import math
import tempfile
import unittest
from pathlib import Path

from conformation_grounding.week2_contact_gate import (
    primary_contact, verifier_contact, primary_gate, verifier_gate,
    primary_distance, verifier_distance, solve_v2, read_primary, read_verifier,
    edge_case_evidence, control_cases,
)


def cif_fixture(rows):
    header = '''data_edge_case
_entry.id EDGE
loop_
_entity.id
_entity.type
1 polymer
loop_
_entity_poly.entity_id
_entity_poly.type
1 'polypeptide(L)'
loop_
_struct_asym.id
_struct_asym.entity_id
X 1
loop_
_entity_poly_seq.entity_id
_entity_poly_seq.num
_entity_poly_seq.mon_id
_entity_poly_seq.hetero
1 1 ALA n
1 2 GLY n
1 3 SER n
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_entity_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.auth_seq_id
_atom_site.auth_comp_id
_atom_site.auth_asym_id
_atom_site.auth_atom_id
_atom_site.pdbx_PDB_model_num
'''
    return header+'\n'.join(rows)+'\n'


def atom(serial, position=1, occupancy='1.0', alt='.', x='1.0', model=1):
    name = {1: 'ALA', 2: 'GLY', 3: 'SER'}[position]
    insertion = 'A' if position == 2 else '?'
    auth = 10 if position in (1, 2) else 11
    return f'ATOM {serial} C CA {alt} {name} X 1 {position} {insertion} {x} 2.0 3.0 {occupancy} 20.0 {auth} {name} B CA {model}'


class Week2ContactGateTests(unittest.TestCase):
    def test_contact_cutoff_and_buffer_are_distinct(self):
        self.assertFalse(primary_contact(8., 8.)['contact_A'])
        self.assertFalse(primary_contact(8., 8.)['clear_subset'])
        for a, b, expected in [(7., 9., 'lost'), (9., 7., 'gained'), (7., 7., 'retained'), (9., 9., 'absent')]:
            p, v = primary_contact(a, b), verifier_contact(a, b)
            self.assertEqual(p, v)
            self.assertEqual(p['change'], expected)
            self.assertTrue(p['clear_subset'])
        self.assertFalse(primary_contact(math.nextafter(7., 8.), 9.)['clear_subset'])
        self.assertFalse(primary_contact(7., math.nextafter(9., 8.))['clear_subset'])

    def test_invalid_distances_are_not_stable_or_absent(self):
        for bad in (float('nan'), float('inf'), -float('inf'), -1., True, None, '8'):
            for labeler in (primary_contact, verifier_contact, primary_gate, verifier_gate):
                with self.subTest(bad=bad, labeler=labeler.__name__):
                    with self.assertRaises(ValueError):
                        labeler(bad, 8.)

    def test_gate_inclusive_boundaries(self):
        for a, b, expected in [(0., .5, 'stable'), (.5, 0., 'stable'),
                               (0., math.nextafter(.5, 1.), 'increased'),
                               (math.nextafter(.5, 1.), 0., 'decreased')]:
            self.assertEqual(primary_gate(a, b), verifier_gate(a, b))
            self.assertEqual(primary_gate(a, b)['direction'], expected)
        for band in (-.5, float('nan'), float('inf'), True):
            with self.assertRaises(ValueError):
                primary_gate(1., 2., band)

    def test_centroid_has_correct_definition(self):
        xyz = {'a': [0, 0, 0], 'b': [2, 0, 0], 'c': [1, 3, 0]}
        self.assertEqual(primary_distance(xyz, [['a', 'b'], ['c']]), 3.)
        self.assertEqual(verifier_distance(xyz, [['a', 'b'], ['c']]), 3.)
        self.assertNotEqual(math.dist(xyz['a'], xyz['c']), 3.)

    def test_fail_closed_missing_empty_duplicate_overlapping_groups(self):
        base = {'task': 'gate', 'unit': 'angstrom', 'coordinates_A': {'a': [0, 0, 0], 'b': [1, 0, 0]},
                'coordinates_B': {'a': [0, 0, 0], 'b': [1, 0, 0]}}
        for groups in ([[], ['a']], [['a', 'a'], ['b']], [['a'], ['a']], [['a'], ['missing']], None):
            result = solve_v2({**base, 'groups': groups})
            self.assertTrue(result['abstain'])
            self.assertIsNone(result['label'])
            self.assertIsNone(result['distance_A_angstrom'])

    def test_truth_facts_nonfinite_negative_boolean_rejected(self):
        base = {'task': 'gate', 'unit': 'angstrom', 'groups': [['a'], ['b']], 'distance_fact_B_angstrom': 8.}
        for value in (float('nan'), float('inf'), -1., True, None):
            self.assertTrue(solve_v2({**base, 'distance_fact_A_angstrom': value})['abstain'])
        self.assertFalse(solve_v2({**base, 'distance_fact_A_angstrom': 8.})['abstain'])

    def test_explicit_unit_required_and_buffer_quarantined(self):
        base = {'task': 'contact', 'groups': [['a'], ['b']], 'distance_fact_A_angstrom': 7., 'distance_fact_B_angstrom': 9.}
        self.assertTrue(solve_v2(base)['abstain'])
        self.assertTrue(solve_v2({**base, 'unit': 'nm'})['abstain'])
        self.assertFalse(solve_v2({**base, 'unit': 'angstrom'})['abstain'])
        self.assertEqual(solve_v2({**base, 'unit': 'angstrom', 'distance_fact_A_angstrom': 8.})['reason'], 'contact_threshold_buffer')

    def test_contact_cannot_use_group_centroids(self):
        result = solve_v2({'task': 'contact', 'unit': 'angstrom', 'groups': [['a', 'b'], ['c']],
                           'distance_fact_A_angstrom': 6., 'distance_fact_B_angstrom': 10.})
        self.assertTrue(result['abstain'])

    def test_generated_controls_include_stable_and_change(self):
        for task, distances in [('contact', (6., 10.)), ('gate', (4., 4.2))]:
            a = {1: [0., 0., 0.], 2: [distances[0], 0., 0.]}
            b = {1: [0., 0., 0.], 2: [distances[1], 0., 0.]}
            rows = control_cases('synthetic', task, a, b, [[1], [2]])
            self.assertTrue(all(r['passed'] for r in rows))
            self.assertGreaterEqual(len(rows), 20)

    def test_explicit_edge_evidence(self):
        self.assertTrue(all(row['passed'] for row in edge_case_evidence()))

    def parse(self, rows):
        workspace = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory(dir=workspace/'review', prefix='week2_contact_gate_test_') as directory:
            self.assertTrue(Path(directory).resolve().is_relative_to(workspace/'review'))
            path = Path(directory)/'edge.cif'
            path.write_text(cif_fixture(rows), encoding='utf-8')
            return read_primary(path, 'B', 'X'), read_verifier(path, 'B', 'X')

    def test_raw_parser_insertions_missing_positions_and_model_one(self):
        p, v = self.parse([atom(1), atom(2, position=2), atom(3, position=1, model=2, x='9.0')])
        self.assertEqual(set(p['coords']), {1, 2})
        self.assertEqual(set(v['coords']), {1, 2})
        self.assertEqual(p['chemical_sequence'], ['ALA', 'GLY', 'SER'])
        self.assertEqual(v['chemical_sequence'], p['chemical_sequence'])
        self.assertEqual(p['mapping'][2]['auth_seq_id'], '10')
        self.assertEqual(v['mapping'][2]['insertion_code'], 'A')
        self.assertEqual(p['coords'][1][0], 1.)
        self.assertEqual(v['coords'][1][0], 1.)

    def test_raw_negative_zero_nan_occupancy_is_excluded(self):
        for bad in ('-0.1', '0', 'nan', '1.2'):
            with self.subTest(occupancy=bad):
                p, v = self.parse([atom(1, occupancy=bad), atom(2, position=2)])
                self.assertNotIn(1, p['coords'])
                self.assertNotIn(1, v['coords'])
                self.assertIn(1, p['excluded'])
                self.assertIn(1, v['excluded'])

    def test_raw_nonfinite_coordinate_excluded(self):
        for bad in ('nan', 'inf'):
            p, v = self.parse([atom(1, x=bad), atom(2, position=2)])
            self.assertNotIn(1, p['coords'])
            self.assertNotIn(1, v['coords'])

    def test_raw_altloc_or_duplicate_ca_excluded(self):
        for first in ([atom(1, alt='A')], [atom(1), atom(2)], [atom(1, alt='A'), atom(2, alt='B')]):
            p, v = self.parse(first+[atom(3, position=2)])
            self.assertNotIn(1, p['coords'])
            self.assertNotIn(1, v['coords'])
            self.assertIn(2, p['coords'])

    def test_partial_occupancy_retained_for_explicit_quality_strata(self):
        p, v = self.parse([atom(1, occupancy='.51'), atom(2, position=2)])
        self.assertIn(1, p['coords'])
        self.assertAlmostEqual(p['mapping'][1]['occupancy'], .51)
        self.assertAlmostEqual(v['mapping'][1]['occupancy'], .51)


if __name__ == '__main__':
    unittest.main()
