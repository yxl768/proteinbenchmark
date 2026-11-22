import copy
import unittest
from conformation_grounding.publication_admission import (
    canonical, join_contacts, quality_tier, summarize_contacts, unique_index, validate_dependencies)

class PublicationAdmissionTests(unittest.TestCase):
    def fixture(self, root='.', partition='development'):
        mid=canonical(root,'p1'); m={'member_id':mid,'historical_split':'development',
            'recommended_partition':partition,'partition_reasons':['source restriction'],
            'dependency_group_id':'d1','homology_component_id':'h1','sequence_group_ids':['s1'],'evaluation_authorized':False}
        p={'pair_id':root+'::p1','dataset_root':root,'local_pair_id':'p1','frozen_split':'development',
            'total_questions':2,'qualified_questions':2,'has_qualified_changed_and_stable':True,'pair_quarantine_reasons':[]}
        qs=[]; ds=[]
        for i,label in enumerate(['gained','absent']):
            local='q'+str(i); qid=canonical(root,local)
            qs.append({'question_id':root+'::'+local,'pair_id':p['pair_id'],'dataset_root':root,
                'local_question_id':local,'local_pair_id':'p1','sequence_group_id':'s1',
                'quality_qualified':True,'quarantine_reasons':[],'primary_label':{'change':label}})
            ds.append({'question_id':qid,'member_id':mid,'recommended_partition':partition,
                'dependency_group_id':'d1','homology_component_id':'h1','formal_test_evaluation_authorized':False})
        return qs,[p],[m],ds

    def test_namespaced_ids_do_not_merge_pairs(self):
        a=self.fixture(); b=self.fixture('datasets/expanded_v2')
        args=[a[i]+b[i] for i in range(4)]
        q,p=join_contacts(*args)
        self.assertEqual(len({r['question_id'] for r in q}),4)
        self.assertEqual(len(p),2)

    def test_removing_only_changed_question_downgrades_pair(self):
        q,p,m,d=self.fixture();q[0]['quality_qualified']=False;q[0]['quarantine_reasons']=['low occupancy']
        p[0]['qualified_questions']=1;p[0]['has_qualified_changed_and_stable']=False
        result,pairs=join_contacts(q,p,m,d)
        self.assertEqual([r['quality_tier'] for r in result],['quality_quarantine','stable_only_auxiliary'])
        self.assertEqual(result[1]['admission_role'],'development_auxiliary')
        self.assertEqual(result[0]['quarantine_reasons'],['low occupancy'])

    def test_heldout_never_auto_authorized(self):
        q,p=join_contacts(*self.fixture(partition='heldout_candidate_not_authorized'))
        self.assertTrue(all(r['quality_tier']=='paired_core' for r in q))
        self.assertTrue(all(r['admission_role']=='heldout_candidate_not_authorized' for r in q))
        self.assertTrue(all(r['formal_test_authorized'] is False for r in q))

    def test_partition_quarantine_cannot_be_quality_override(self):
        q,p=join_contacts(*self.fixture(partition='quarantine_exposed_component'))
        self.assertTrue(all(r['admission_role']=='quarantine' for r in q))
        self.assertEqual(q[0]['partition_reasons'],['source restriction'])

    def test_dependency_mismatch_fails_closed(self):
        q,p,m,d=self.fixture();d[0]['dependency_group_id']='wrong'
        with self.assertRaisesRegex(ValueError,'Dependency'):join_contacts(q,p,m,d)

    def test_qualified_with_reason_is_rejected(self):
        q,p,m,d=self.fixture();q[0]['quarantine_reasons']=['known chemistry mismatch']
        with self.assertRaisesRegex(ValueError,'quarantine reasons'):join_contacts(q,p,m,d)

    def test_missing_question_pair_fails(self):
        q,p,m,d=self.fixture();q[0]['pair_id']='unknown'
        with self.assertRaisesRegex(ValueError,'Missing pair'):join_contacts(q,p,m,d)

    def test_shared_group_is_not_question_or_pair_count(self):
        a=self.fixture();b=self.fixture('datasets/expanded_v2');q,p=join_contacts(*[a[i]+b[i] for i in range(4)])
        s=summarize_contacts(q,p)['by_recommended_partition']['development']['tiers']['paired_core']
        self.assertEqual((s['questions'],s['pairs'],s['dependency_groups']),(4,2,1))

    def test_duplicate_ids_rejected(self):
        with self.assertRaisesRegex(ValueError,'Duplicate'):unique_index([{'id':'x'},{'id':'x'}],'id')

    def test_changed_only_not_core(self):
        self.assertEqual(quality_tier(True,['gained','lost']),'changed_only_auxiliary')
        self.assertEqual(quality_tier(False,['gained','retained']),'quality_quarantine')

if __name__=='__main__': unittest.main()
