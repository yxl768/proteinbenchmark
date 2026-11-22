import copy
import unittest

import numpy as np

from conformation_grounding.week1_gating_followup import chemistry_tier, make_requests, measure_pair


def state():
    return {'sequence': 'DR', 'chemical_sequence': ['ASP', 'ARG'],
            'metadata': {'disulfide_topology': []},
            'coords': {1: np.array([0.,0.,0.]), 2: np.array([3.,4.,0.])},
            'independent': {1: [0.,0.,0.], 2: [3.,4.,0.]},
            'mapping': {1: {'auth_seq_id':'39','insertion_code':'?','residue_name':'ASP','occupancy':1.},
                        2: {'auth_seq_id':'254','insertion_code':'?','residue_name':'ARG','occupancy':1.}}}


DEFINITION = {'groups': [[39],[254]], 'expected_residues': {'39':'ASP','254':'ARG'}}


class GateFollowupTests(unittest.TestCase):
    def test_missing_position_abstains_instead_of_interpolation(self):
        a, b = state(), state()
        del b['mapping'][2]
        with self.assertRaisesRegex(ValueError, '254_missing'):
            measure_pair(a,b,DEFINITION)

    def test_sequence_or_disulfide_difference_rejected(self):
        a, b = state(), state()
        b['chemical_sequence'][0] = 'GLU'
        with self.assertRaisesRegex(ValueError, 'chemical_sequence'):
            measure_pair(a,b,DEFINITION)
        b = state()
        b['metadata']['disulfide_topology'] = [[1,2]]
        with self.assertRaisesRegex(ValueError, 'disulfide'):
            measure_pair(a,b,DEFINITION)

    def test_partial_occupancy_and_independent_disagreement_rejected(self):
        a, b = state(), state()
        b['mapping'][2]['occupancy'] = .5
        with self.assertRaisesRegex(ValueError, 'partial_occupancy'):
            measure_pair(a,b,DEFINITION)
        b = state()
        b['independent'][2] = [9.,9.,9.]
        with self.assertRaisesRegex(ValueError, 'independent_geometry'):
            measure_pair(a,b,DEFINITION)

    def test_preparation_chemistry_is_not_inferred_from_canonical_sequence(self):
        source = {'methylated_pdbs':['BOUND1','BOUND2']}
        self.assertEqual(chemistry_tier(source,'APO','BOUND1'), 'excluded_preparation_chemistry_mismatch')
        self.assertEqual(chemistry_tier(source,'BOUND1','BOUND2'), 'conditional_sitewise_methylation_unverified')
        self.assertEqual(chemistry_tier({},'A','B'), 'strict_literature_gate_geometry')

    def test_stable_is_retained_and_all_controls_hold(self):
        a, b = state(), state()
        result = measure_pair(a,b,DEFINITION)
        self.assertEqual(result['direction'],'stable')
        requests, checks = make_requests('synthetic',a,b,result)
        self.assertEqual(len(requests),13)
        self.assertTrue(all(row['passed'] for row in checks))


if __name__ == '__main__':
    unittest.main()
