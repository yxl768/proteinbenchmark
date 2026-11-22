import copy
import math
import unittest

from conformation_grounding.publication_contact import (
    assess_endpoint, compare_parsers, deposited_chemistry, known_preparation_reasons,
    label_reasons, qualified_id)
from conformation_grounding.week2_contact_gate import primary_contact


class PublicationContactTests(unittest.TestCase):
    def test_dataset_ids_cannot_collide(self):
        self.assertNotEqual(qualified_id('.', 'pair_0001'), qualified_id('datasets/expanded_v2', 'pair_0001'))
        self.assertEqual(qualified_id('datasets\\expanded_v2', 'pair_0001'), 'datasets/expanded_v2::pair_0001')

    @staticmethod
    def parsed():
        return {'chemical_sequence':['ALA'], 'coords':{1:[1.,2.,3.]}, 'excluded':{},
                'mapping':{1:{'atom_site_id':'17','position':1,'auth_chain':'C','label_chain':'AA',
                             'auth_seq_id':'-1','residue_name':'ALA','entity_id':'1',
                             'insertion_code':'B','occupancy':.8}}}

    def test_independent_mapping_uses_insertion_codes(self):
        p, v = self.parsed(), self.parsed()
        self.assertEqual(compare_parsers(p,v),0.)
        v['mapping'][1]['insertion_code']='C'
        with self.assertRaisesRegex(ValueError,'insertion_code'):
            compare_parsers(p,v)

    def test_independent_sequence_must_include_unresolved_positions(self):
        p, v = self.parsed(), self.parsed()
        p['chemical_sequence'].append('GLY')
        with self.assertRaisesRegex(ValueError,'full_sequence'):
            compare_parsers(p,v)

    def test_identical_distance_does_not_excuse_wrong_atom_mapping(self):
        p, v = self.parsed(), self.parsed()
        v['mapping'][1]['atom_site_id']='18'
        with self.assertRaisesRegex(ValueError,'atom_site_id'):
            compare_parsers(p,v)

    def test_ca_occupancy_boundary_and_missing_backbone(self):
        p = self.parsed()
        atoms = {1:{name:[{'altloc':'','occupancy':.8,'xyz':[1.,2.,3.],'B':10.}]
                    for name in ('N','CA','C','O')}}
        stats={'median':10.,'MAD':0.,'p90':10.}
        self.assertEqual(assess_endpoint([1],p,atoms,{},stats)[1],[])
        p['mapping'][1]['occupancy']=.799999
        self.assertIn('CA_occupancy_below_0_8',assess_endpoint([1],p,atoms,{},stats)[1])
        del atoms[1]['O']
        self.assertIn('backbone_incomplete_or_ambiguous',assess_endpoint([1],p,atoms,{},stats)[1])

    def test_nan_backbone_is_never_valid(self):
        p=self.parsed()
        atoms={1:{name:[{'altloc':'','occupancy':1.,'xyz':[1.,2.,3.],'B':10.}]
                  for name in ('N','CA','C','O')}}
        atoms[1]['N'][0]['xyz'][0]=float('nan')
        self.assertIn('nonfinite_endpoint_backbone_coordinate',
                      assess_endpoint([1],p,atoms,{}, {'median':10.,'MAD':0.,'p90':10.})[1])

    def test_alternate_ca_is_not_interpolated(self):
        p=self.parsed(); p['coords']={};p['excluded']={1:'ambiguous_or_alternate_CA'}
        atoms={1:{'CA':[{'altloc':'A','occupancy':1.,'xyz':[1.,2.,3.],'B':10.}]}}
        self.assertIn('ambiguous_or_alternate_CA',
                      assess_endpoint([1],p,atoms,{}, {'median':10.,'MAD':0.,'p90':10.})[1])

    def test_moda_preparation_difference_is_explicit_and_symmetric(self):
        expected=['known_ModA_apo_bound_preparation_methylation_mismatch']
        self.assertEqual(known_preparation_reasons('7t4z','7t5a'),expected)
        self.assertEqual(known_preparation_reasons('7T5A','7T4Z'),expected)
        self.assertEqual(known_preparation_reasons('7T50','7T51'),['ModA_sitewise_methylation_equivalence_unverified'])
        self.assertEqual(known_preparation_reasons('3K6V','3K6X'),[])

    def test_non_target_covalent_connection_does_not_exclude_target(self):
        doc={'_struct_conn.conn_type_id':['covale','disulf'],
             '_struct_conn.ptnr1_label_asym_id':['B','A'],
             '_struct_conn.ptnr2_label_asym_id':['C','A'],
             '_struct_conn.ptnr1_label_seq_id':['1','2'],
             '_struct_conn.ptnr2_label_seq_id':['1','9']}
        result=deposited_chemistry(doc,'authA','A')
        self.assertEqual(result['quarantine_reasons'],[])
        self.assertEqual(result['disulfide_topology'],[[2,9]])
        doc['_struct_conn.ptnr2_label_asym_id'][1]='B'
        self.assertIn('interchain_disulfide',deposited_chemistry(doc,'authA','A')['quarantine_reasons'])

    def test_duplicate_disulfide_records_are_one_undirected_edge(self):
        doc={'_struct_conn.conn_type_id':['disulf','disulf'],
             '_struct_conn.ptnr1_label_asym_id':['A','A'],
             '_struct_conn.ptnr2_label_asym_id':['A','A'],
             '_struct_conn.ptnr1_label_seq_id':['2','9'],
             '_struct_conn.ptnr2_label_seq_id':['9','2']}
        self.assertEqual(deposited_chemistry(doc,'authA','A')['disulfide_topology'],[[2,9]])

    def test_threshold_buffer_stable_and_hard_negative_protocol(self):
        self.assertIn('contact_threshold_buffer',label_reasons([1,7],primary_contact(7.01,9.),{'A':7.01,'B':9.}))
        self.assertIn('stable_control_delta_above_0_5',label_reasons([1,7],primary_contact(5.,6.),{'A':5.,'B':6.}))
        self.assertIn('absent_control_distance_above_14',label_reasons([1,7],primary_contact(14.01,14.01),{'A':14.01,'B':14.01}))
        self.assertEqual(label_reasons([1,7],primary_contact(7.,9.),{'A':7.,'B':9.}),[])


if __name__=='__main__':
    unittest.main()
