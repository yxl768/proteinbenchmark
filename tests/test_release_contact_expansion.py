import unittest
from conformation_grounding.release_contact_expansion import candidates,exclude_candidate_pool,pair_prefix
from conformation_grounding.week2_contact_gate import control_cases


class ExpansionTests(unittest.TestCase):
    def test_source_groups_and_duplicate_upstream_rows(self):
        row={'holo_pdb_id':'2ABC','uniprot_id':'U1','apo_chain':'A','holo_chain':'B',
             'apo_pocket_selection':['A_1'],'holo_pocket_selection':['B_1']}
        body={'1ABC':[row,row]}
        self.assertEqual(len(candidates(body,set())),1)
        self.assertEqual(candidates(body,{'U1'}),[])
        self.assertEqual(candidates(body,set()),candidates(body,set()))

    def test_unqueried_missing_residues_do_not_change_query_controls(self):
        # State-specific unresolved residues outside the query are permissible.
        a={1:[4.,8.,9.],10:[0.,0.,0.],20:[6.,0.,0.]}
        b={2:[9.,8.,1.],10:[0.,0.,0.],20:[10.,0.,0.]}
        positions=[10,20]
        rows=control_cases('query','contact',{p:a[p] for p in positions},{p:b[p] for p in positions},[[10],[20]])
        self.assertTrue(rows)
        self.assertTrue(all(r['passed'] for r in rows))

    def test_empty_unused_source_population(self):
        self.assertEqual(candidates({},set()),[])

    def test_shards_disjoint_by_either_source_group_or_sequence(self):
        old=[{'source_group':'g1','sequence_group_id':'s1'}]
        rows=[{'candidate_id':'a','source_group':'g1','sequence_group_id':'s2'},
              {'candidate_id':'b','source_group':'g2','sequence_group_id':'s1'},
              {'candidate_id':'c','source_group':'g3','sequence_group_id':'s3'}]
        kept,excluded=exclude_candidate_pool(rows,old)
        self.assertEqual([r['candidate_id'] for r in kept],['c'])
        self.assertEqual(len(excluded),2)

    def test_prefix_defaults_remain_legacy_and_paths_are_rejected(self):
        self.assertEqual(pair_prefix(None,False),'r3')
        self.assertEqual(pair_prefix(None,True),'r4')
        self.assertEqual(pair_prefix('r5',True),'r5')
        with self.assertRaises(ValueError):pair_prefix('../bad',True)
