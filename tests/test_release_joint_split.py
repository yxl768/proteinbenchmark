import unittest
from types import SimpleNamespace
from conformation_grounding.release_joint_split import identity,gate_owner,qualifies_alignment,propagate_version_uncertainty,include_final_asset
from conformation_grounding.publication_splits import connect_members
from tests.test_publication_splits import member


class JointSplitTests(unittest.TestCase):
    def test_scratch_reparse_point_excluded_before_stat(self):
        def inaccessible():raise OSError('Windows cannot stat Cygwin reparse point')
        scratch=SimpleNamespace(parts=('joint','mmseqs_work','latest'),name='latest',is_file=inaccessible)
        self.assertFalse(include_final_asset(scratch))
        regular=SimpleNamespace(parts=('joint','members.jsonl'),name='members.jsonl',is_file=lambda:True)
        self.assertTrue(include_final_asset(regular))
        lock=SimpleNamespace(parts=('joint','joint.lock.json'),name='joint.lock.json',is_file=inaccessible)
        self.assertFalse(include_final_asset(lock))

    def test_state_reversal_reuses_original_owner(self):
        refs=[{'pdb':'1abc','label_chain':'A'},{'pdb':'2DEF','label_chain':'B'}]
        old={identity(refs):{'member_id':'old:test_pair','historical_split':'test_candidate'}}
        self.assertEqual(gate_owner(refs[::-1],old,'new'),('old:test_pair',True))
        self.assertEqual(old[identity(refs)]['historical_split'],'test_candidate')

    def test_same_pdb_different_target_chain_not_reused(self):
        refs=[{'pdb':'1ABC','label_chain':'A'},{'pdb':'2DEF','label_chain':'B'}]
        old={identity(refs):{'member_id':'old:test_pair'}}
        changed=[{'pdb':'1ABC','label_chain':'C'},refs[1]]
        self.assertEqual(gate_owner(changed,old,'new'),('gate_completion:new',False))
        with self.assertRaises(ValueError):gate_owner(changed,old,'new','old:test_pair')

    def test_global_rule_requires_both_coverages(self):
        self.assertTrue(qualifies_alignment(.3,60,.8,.8))
        self.assertFalse(qualifies_alignment(.3,60,1.,.799))

    def test_local_domain_rule_retained_at_boundary(self):
        self.assertTrue(qualifies_alignment(.4,80,.3,.4))
        self.assertFalse(qualifies_alignment(.4,79,.3,.4))
        self.assertFalse(qualifies_alignment(.3999,80,.3,.4))

    def test_indirect_exposure_cross_version_is_quarantined_without_false_merge(self):
        rows=[member('dev','development',[['ECOD','v1','A']]),
              member('bridge',keys=[['ECOD','v1','A'],['CATH','putative','B']]),
              member('candidate',keys=[['CATH','v4_3_0','B']])]
        _,conflicts=connect_members(rows)
        propagate_version_uncertainty(rows,conflicts)
        self.assertEqual(rows[-1]['recommended_partition'],'quarantine_unresolved_domain_version')
        self.assertNotEqual(rows[-1]['homology_component_id'],rows[0]['homology_component_id'])

    def test_uncertain_version_chain_propagates_to_fixed_point(self):
        rows=[member('dev','development',[['CATH','putative','A']]),
              member('bridge',keys=[['CATH','v4_3_0','A'],['CATH','putative','B']]),
              member('candidate',keys=[['CATH','v4_3_0','B']])]
        _,conflicts=connect_members(rows);propagate_version_uncertainty(rows,conflicts)
        self.assertEqual(rows[-1]['recommended_partition'],'quarantine_unresolved_domain_version')
        self.assertEqual(len({r['homology_component_id'] for r in rows}),3)


if __name__=='__main__':unittest.main()
