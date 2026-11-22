import copy
import math
import unittest
import numpy as np

from conformation_grounding.task_expansion_gates import map_author_groups
from conformation_grounding.task_expansion_interface import classify,symmetric_matrix


class LiteratureMappingTests(unittest.TestCase):
    def fixture(self):
        return {'mapping':{3:{'auth_seq_id':'42','insertion_code':'?','residue_name':'GLN','occupancy':1.},
                           9:{'auth_seq_id':'137','insertion_code':'.','residue_name':'LYS','occupancy':1.}}}

    def test_author_number_is_not_array_index(self):
        self.assertEqual(map_author_groups(self.fixture(),[[42],[137]],{'42':'GLN','137':'LYS'}),[[3],[9]])

    def test_missing_or_duplicate_literature_position_is_rejected(self):
        source=self.fixture();source['mapping'].pop(9)
        with self.assertRaisesRegex(ValueError,'missing_or_ambiguous'):
            map_author_groups(source,[[137]],{'137':'LYS'})
        source=self.fixture();source['mapping'][10]=copy.deepcopy(source['mapping'][9])
        with self.assertRaisesRegex(ValueError,'missing_or_ambiguous'):
            map_author_groups(source,[[137]],{'137':'LYS'})

    def test_insertion_variant_cannot_be_silently_substituted(self):
        source=self.fixture();source['mapping'][9]['insertion_code']='A'
        with self.assertRaisesRegex(ValueError,'missing_or_ambiguous'):
            map_author_groups(source,[[137]],{'137':'LYS'})

    def test_wrong_chemical_identity_and_partial_occupancy_are_rejected(self):
        source=self.fixture();source['mapping'][9]['residue_name']='CYS'
        with self.assertRaisesRegex(ValueError,'identity_mismatch'):
            map_author_groups(source,[[137]],{'137':'LYS'})
        source=self.fixture();source['mapping'][9]['occupancy']=.9
        with self.assertRaisesRegex(ValueError,'full_occupancy'):
            map_author_groups(source,[[137]],{'137':'LYS'})


class SymmetricInterfaceTests(unittest.TestCase):
    def chains(self):
        def chain(coords):
            return {'residues':{i+1:{'CA':{'primary':[xyz]}} for i,xyz in enumerate(coords)}}
        # Each direction is deliberately different. Using one arbitrary chain
        # direction would be scientifically invalid for an unlabelled homodimer.
        return [chain([[0.,0.,0.],[10.,0.,0.]]),chain([[2.,0.,0.],[30.,0.,0.]])]

    def test_metric_is_exchange_symmetric_and_retains_minimum_direction(self):
        c=self.chains();m=symmetric_matrix(c,[1,2],'primary')
        self.assertEqual(m[0,1],8.)
        np.testing.assert_array_equal(m,m.T)
        np.testing.assert_array_equal(m,symmetric_matrix(c[::-1],[1,2],'primary'))

    def test_global_rotation_translation_preserves_interface(self):
        c=self.chains();baseline=symmetric_matrix(c,[1,2],'primary')
        for chain in c:
            for residue in chain['residues'].values():
                x,y,z=residue['CA']['primary'][0]
                residue['CA']['primary'][0]=[-y+113.,x-29.,z+7.]
        np.testing.assert_allclose(baseline,symmetric_matrix(c,[1,2],'primary'),atol=1e-12)

    def test_independently_aligning_chains_would_change_labels(self):
        c=self.chains();baseline=symmetric_matrix(c,[1,2],'primary')
        for residue in c[1]['residues'].values():residue['CA']['primary'][0][0]+=50.
        self.assertFalse(np.allclose(baseline,symmetric_matrix(c,[1,2],'primary')))

    def test_buffer_is_not_silently_given_binary_truth(self):
        for a,b in [(7.9,10.),(5.,8.1),(8.,8.)]:self.assertIsNone(classify(a,b))
        self.assertEqual(classify(7.5,8.5),'lost')
        self.assertEqual(classify(8.5,7.5),'gained')

    def test_stable_requires_delta_and_local_distance_support(self):
        self.assertEqual(classify(9.,9.5),'absent')
        self.assertIsNone(classify(9.,9.51))
        self.assertIsNone(classify(30.,30.))
        for x in [math.nan,math.inf,-1.]:
            with self.assertRaises(ValueError):classify(x,10.)


if __name__=='__main__':unittest.main()
