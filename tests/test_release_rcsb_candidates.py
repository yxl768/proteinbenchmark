import unittest
from conformation_grounding.release_rcsb_candidates import extract_groups,make_candidates,make_query,source_protein

def entity(name,seq='ACDEFGHIK',raw=None,auth='B',label='AA'):
 return {'rcsb_id':name,'entity_poly':{'pdbx_seq_one_letter_code_can':seq,'pdbx_seq_one_letter_code':raw or seq},
  'rcsb_polymer_entity_container_identifiers':{'entry_id':name.split('_')[0]},
  'polymer_entity_instances':[{'rcsb_polymer_entity_instance_container_identifiers':{'auth_asym_id':auth,'asym_id':label}}]}

class RCSBCandidateTests(unittest.TestCase):
 def run_pairs(self,a,b,mapper=None,exposed=None):
  group={'source_group':'1_100','selected_entity_ids':[a['rcsb_id'],b['rcsb_id']]}
  return make_candidates([group],{a['rcsb_id']:a,b['rcsb_id']:b},mapper or {},exposed or set(),'protocol-sha')
 def test_query_only_experimental_bounded_proteins_group_count_sort(self):
  query=make_query();options=query['request_options']
  self.assertEqual(options['group_by']['similarity_cutoff'],100)
  self.assertEqual(options['sort'],[{'sort_by':'count','direction':'desc'}])
  self.assertEqual(query['return_type'],'polymer_entity')
  attrs={x['parameters']['attribute']:x['parameters'] for x in query['query']['nodes']}
  self.assertEqual(attrs['rcsb_entry_info.resolution_combined']['value'],3.)
  self.assertEqual(attrs['rcsb_entry_info.structure_determination_methodology']['value'],'experimental')
 def test_same_pdb_entities_do_not_meet_distinct_pdb_count(self):
  body={'group_set':[{'identifier':'g','result_set':[{'identifier':'1ABC_1'},{'identifier':'1ABC_2'}]}]}
  self.assertEqual(extract_groups(body)[0]['distinct_pdb_count'],1)
 def test_cluster_does_not_override_full_sequence_mismatch(self):
  rows,exclusions=self.run_pairs(entity('1ABC_1'),entity('2ABC_1',seq='ACDEFGHIKL'))
  self.assertEqual(rows,[]);self.assertTrue(exclusions)
 def test_raw_modified_sequence_mismatch_rejected(self):
  rows,_=self.run_pairs(entity('1ABC_1',raw='A(MSE)C'),entity('2ABC_1',raw='AMC'))
  self.assertEqual(rows,[])
 def test_ambiguous_canonical_sequence_rejected(self):
  rows,exclusions=self.run_pairs(entity('1ABC_1',seq='ACDX'),entity('2ABC_1',seq='ACDX'))
  self.assertEqual(rows,[]);self.assertTrue(any('ambiguous' in e['reason'] for e in exclusions))
 def test_auth_label_mapping_preserved_without_zipping_arrays(self):
  a=entity('1ABC_1',auth='C',label='Z');a['rcsb_polymer_entity_container_identifiers']['auth_asym_ids']=['wrong']
  self.assertEqual(source_protein(a)['chains'],[{'auth':'C','label':'Z'}])
  rows,_=self.run_pairs(a,entity('2ABC_1'))
  self.assertEqual(rows[0]['reference_A']['chain'],'C') if rows[0]['pdb_A']=='1ABC' else self.assertEqual(rows[0]['reference_B']['chain'],'C')
 def test_unknown_domains_cannot_be_claimed_unexposed(self):
  rows,_=self.run_pairs(entity('1ABC_1'),entity('2ABC_1'))
  self.assertEqual(rows[0]['acquisition_priority'],1)
  self.assertFalse(rows[0]['formal_test_authorized']);self.assertFalse(rows[0]['geometry_validated'])
 def test_official_exposure_priority_is_conservative(self):
  key=('ECOD_OFFICIAL_H','v295.2','1.1')
  mapping={('1ABC','B'):{'domain_keys':[key]},('2ABC','B'):{'domain_keys':[key]}}
  rows,_=self.run_pairs(entity('1ABC_1'),entity('2ABC_1'),mapping,{key})
  self.assertEqual(rows[0]['acquisition_priority'],2)
  self.assertTrue(rows[0]['official_ecod_overlaps_historical_exposed'])
 def test_known_unexposed_requires_both_sides(self):
  key=('ECOD_OFFICIAL_H','v295.2','9.1')
  mapping={('1ABC','B'):{'domain_keys':[key]},('2ABC','B'):{'domain_keys':[key]}}
  rows,_=self.run_pairs(entity('1ABC_1'),entity('2ABC_1'),mapping)
  self.assertEqual(rows[0]['acquisition_priority'],0)

if __name__=='__main__':unittest.main()
