import unittest
from conformation_grounding.publication_splits import connect_members


def member(mid,role='test_candidate',keys=None,seq=None,pdb=None,annotated=True):
    return {'member_id':mid,'historical_split':role,'partition_exposed':role!='test_candidate',
            'sequence_group_ids':seq or [mid], 'pdb_ids':pdb or [mid], 'family_component_ids':[],
            'domain_keys':keys or [],'both_states_annotated':annotated}


class PublicationSplitTest(unittest.TestCase):
    def test_transitive_domain_bridge(self):
        rows=[member('dev','development',[['ECOD','v1','A']]),
              member('bridge',keys=[['ECOD','v1','A'],['CATH','v1','B']]),
              member('test',keys=[['CATH','v1','B']])]
        connect_members(rows)
        self.assertEqual(rows[2]['recommended_partition'],'quarantine_exposed_component')
        self.assertEqual(len({r['homology_component_id'] for r in rows}),1)

    def test_version_is_not_silently_equivalent(self):
        rows=[member('dev','development',[['ECOD','v1','A']]),member('test',keys=[['ECOD','v2','A']])]
        _,unresolved=connect_members(rows)
        self.assertEqual(len(unresolved),1)
        self.assertNotEqual(rows[0]['homology_component_id'],rows[1]['homology_component_id'])
        self.assertEqual(rows[1]['recommended_partition'],'quarantine_unresolved_domain_version')

    def test_missing_domains_cannot_pass(self):
        rows=[member('missing',annotated=False)];connect_members(rows)
        self.assertEqual(rows[0]['recommended_partition'],'quarantine_unknown_domain')

    def test_shared_structure_and_sequence_dependent(self):
        rows=[member('new','development',seq=['S'],pdb=['A','B']),member('next',seq=['S'],pdb=['B','C'])]
        connect_members(rows)
        self.assertEqual(rows[0]['dependency_group_id'],rows[1]['dependency_group_id'])
        self.assertEqual(rows[1]['recommended_partition'],'quarantine_exposed_component')

    def test_train_dev_merge_without_erasing_history(self):
        rows=[member('train','train',[['CATH','v1','A']]),member('dev','development',[['CATH','v1','A']])]
        connect_members(rows)
        self.assertEqual(rows[0]['historical_split'],'train')
        self.assertEqual({r['recommended_partition'] for r in rows},{'development'})

    def test_unconnected_is_candidate_not_approved(self):
        rows=[member('test',keys=[['SCOP','v1','X']])];connect_members(rows)
        self.assertEqual(rows[0]['recommended_partition'],'heldout_candidate_not_authorized')
        self.assertFalse(rows[0]['evaluation_authorized'])

    def test_new_sequence_alignment_connects_without_dependency_inflation(self):
        rows=[member('new','development'),member('test')]
        connect_members(rows,[{'a':'new','b':'test','identity':.5,'alignment_length':90}])
        self.assertEqual(rows[1]['recommended_partition'],'quarantine_exposed_component')
        self.assertNotEqual(rows[0]['dependency_group_id'],rows[1]['dependency_group_id'])


if __name__=='__main__':unittest.main()
