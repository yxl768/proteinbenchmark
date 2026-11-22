import unittest
from conformation_grounding.release_public_index import check_identity,task_member_id,coverage,unique_index


class PublicIndexTests(unittest.TestCase):
    def test_duplicate_source_ids_rejected_before_dictionary_overwrite(self):
        for key in ('member_id','public_pair_id','pair_id'):
            with self.assertRaises(ValueError):unique_index([{key:'duplicate'},{key:'duplicate'}],key)

    def test_contact_reversal_preserves_exact_label_chain_identity(self):
        member={'member_id':'m','references':[{'pdb':'1ABC','label_chain':'A'},{'pdb':'2DEF','label_chain':'C'}]}
        states={'A':{'pdb_id':'2def','label_chain':'C'},'B':{'pdb_id':'1abc','label_chain':'A'}}
        check_identity(member,states)
        states['A']['label_chain']='A'
        with self.assertRaises(ValueError):check_identity(member,states)

    def test_interface_target_must_exist_in_actual_assembly(self):
        member={'member_id':'m','references':[{'pdb':'1ABC','label_chain':'A'},{'pdb':'2DEF','label_chain':'C'}]}
        states={'A':{'pdb_id':'1ABC','chains':[{'label_chain':'A'},{'label_chain':'B'}]},
            'B':{'pdb_id':'2DEF','chains':[{'label_chain':'B'},{'label_chain':'C'}]}}
        check_identity(member,states,True)
        states['B']['chains']=[{'label_chain':'B'}]
        with self.assertRaises(ValueError):check_identity(member,states,True)

    def test_ids_map_only_registered_origins(self):
        self.assertEqual(task_member_id({'pair_id':'.::pair_0022'}),'.:pair_0022')
        self.assertEqual(task_member_id({'pair_id':'literature_PotF_6YE0_6YE8'}),'gate_supplement:6YE0_6YE8')
        self.assertEqual(task_member_id({'pair_id':'literature_HIV_1HHP_1HSG'}),'interface_supplement:w1_interface_001')
        with self.assertRaises(ValueError):task_member_id({'pair_id':'invented_family'})
        self.assertEqual(task_member_id({'pair_id':'datasets/expanded_v2::pair_0006'},
            {'datasets/expanded_v2::pair_0006':{'member_id':'assembly_interface_derivative:datasets/expanded_v2:pair_0006'}}),
            'assembly_interface_derivative:datasets/expanded_v2:pair_0006')

    def test_counts_distinguish_questions_pairs_sequences_and_families(self):
        rows=[]
        for pair,labels in [('a',[(True,False),(False,True)]),('b',[(False,True)])]:
            for changed,stable in labels:
                rows.append({'pair_id':pair,'member_id':pair,'changed':changed,'stable':stable,
                    'sequence_group_ids':['same_seq'],'dependency_group_id':'same_dependency','homology_component_id':'same_family'})
        result=coverage(rows)
        self.assertEqual((result['pairs'],result['questions'],result['exact_sequences'],result['homology_components']),(2,3,1,1))
        self.assertEqual(result['changed_and_stable_pairs'],1)
        self.assertEqual(result['stable_only_pairs'],1)


if __name__=='__main__':unittest.main()
