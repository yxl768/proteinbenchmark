import hashlib
import unittest
from conformation_grounding.release_holdout_prefilter import frame_groups, metadata_decision, rank_candidates


class HoldoutPrescreenTests(unittest.TestCase):
    def fixture(self):
        seq='ACDEFGHIKLMN';sid=hashlib.sha256(seq.encode()).hexdigest()
        entity={'sequence':seq,'raw_deposited_sequence':seq}
        row={'candidate_id':'x','source_group':'G','sequence_group_id':sid,'pdb_A':'1AAA','pdb_B':'2AAA',
             'entity_A':'1AAA_1','entity_B':'2AAA_1','official_ecod_domain_keys_A':[['ECOD_OFFICIAL_H','v295.2','1.1']],
             'official_ecod_domain_keys_B':[['ECOD_OFFICIAL_H','v295.2','1.1']]}
        block={'source_groups':[],'PDB_ids':[],'domain_keys':[]}
        return row,{'1AAA_1':entity,'2AAA_1':dict(entity)},block

    def test_full_sequence_selected_even_when_no_selected_source_group(self):
        row,entities,block=self.fixture()
        reasons,_,_=metadata_decision(row,entities,{row['sequence_group_id']},set(),set(),block)
        self.assertIn('actual_exact_sequence_already_selected',reasons)

    def test_unexposed_heldout_is_not_implicitly_blocked(self):
        row,entities,block=self.fixture()
        self.assertEqual(metadata_decision(row,entities,set(),set(),set(),block)[0],[])

    def test_exact_domain_block_and_version_uncertainty_distinct(self):
        row,entities,block=self.fixture();block['domain_keys']=[['ECOD_OFFICIAL_H','v295.2','1.1']]
        self.assertIn('exposed_component_same_version_domain',metadata_decision(row,entities,set(),set(),set(),block)[0])
        block['domain_keys']=[['ECOD_OFFICIAL_H','v290','1.1']]
        self.assertIn('unresolved_domain_version_exposure',metadata_decision(row,entities,set(),set(),set(),block)[0])

    def test_unknown_is_reserve_exclusion(self):
        row,entities,block=self.fixture();row['official_ecod_domain_keys_A']=[]
        self.assertIn('unknown_official_domain_reserve',metadata_decision(row,entities,set(),set(),set(),block)[0])

    def test_api_sequence_inconsistency_is_error_not_scientific_exclusion(self):
        row,entities,block=self.fixture();entities['2AAA_1']['sequence']='X'
        with self.assertRaises(ValueError):metadata_decision(row,entities,set(),set(),set(),block)

    def test_new_frame_excludes_previously_selected_groups(self):
        groups=[{'source_group':str(i),'distinct_pdb_count':2,'distinct_pdb_entities':['A','B'],'seed_order':str(i)} for i in range(3)]
        self.assertEqual([r['source_group'] for r in frame_groups(groups,[groups[1]])],['0','2'])

    def test_rank_keeps_novel_tier_before_related_but_does_not_remove_related(self):
        rows=[{'candidate_id':x,'source_group':x} for x in ('a','b','c')]
        result=rank_candidates(rows,{'a':1,'b':0,'c':0})
        self.assertEqual(result[-1]['candidate_id'],'a')
        self.assertEqual({r['candidate_id'] for r in result},{'a','b','c'})


if __name__=='__main__':unittest.main()
