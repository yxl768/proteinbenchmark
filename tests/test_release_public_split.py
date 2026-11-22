import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from conformation_grounding.publication_splits import connect_members
from conformation_grounding.release_public_split import sanitize,write_rights_notices
from conformation_grounding.io import dump,load,sha256
from conformation_grounding.verify_public_split import verify_records


def member(mid,source,seq,pdb,role='test_candidate',domain='1.1'):
    return {'member_id':mid,'source':source,'sequence_group_ids':[seq],'pdb_ids':pdb,
        'family_component_ids':[],'source_groups':[],'domain_keys':[['ECOD_OFFICIAL_H','v295.2',domain]],
        'both_states_annotated':True,'partition_exposed':role!='test_candidate','historical_split':role,
        'model_exposure':[],'identity_key':[[p,'A'] for p in pdb]}


class PublicSplitTests(unittest.TestCase):
    def test_graph_notice_uses_exact_r1_and_resolves_local_evidence_reference(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory:
            base=Path(directory);rights=base/'rights';r1=base/'r1';out=base/'export'
            for path in (rights,r1,out):path.mkdir()
            for name in ('LICENSE.code','LICENSE.data','LICENSE_SCOPE.md'):(rights/name).write_text(name)
            (rights/'THIRD_PARTY_NOTICES.md').write_text('old r2 notice')
            (r1/'THIRD_PARTY_NOTICES.md').write_text('actual r1; see ecod_r1_rights.json and LICENSE_SCOPE.md')
            record={k:'recorded' for k in ('status','verified_at_utc','asset','license_expression','license_url','record_url','doi','version','transformation','scope')}
            record.update({'version':'295.2-r1','creators':[],
                'evidence':{'source_cache/original.json':'recorded_hash'},
                'actual_upstream_files':[{'file':'domains.gz','workspace_path':'internal/only','source_url':'https://zenodo.org/records/23041269/files/domains.gz','sha256':'recorded_hash'}]})
            dump(r1/'ecod_r1_rights.json',record)
            dump(r1/'supplement.lock.json',{'files':{n:sha256(r1/n) for n in ('THIRD_PARTY_NOTICES.md','ecod_r1_rights.json')}})
            with patch('conformation_grounding.release_public_split.RIGHTS',rights),patch('conformation_grounding.release_public_split.ECOD_RIGHTS',r1):
                write_rights_notices(out)
            self.assertEqual((out/'THIRD_PARTY_NOTICES.md').read_bytes(),(r1/'THIRD_PARTY_NOTICES.md').read_bytes())
            self.assertTrue((out/'LICENSE_SCOPE.md').exists())
            evidence=load(out/'ecod_r1_rights.json')
            self.assertEqual(evidence['version'],'295.2-r1')
            self.assertNotIn('workspace_path',evidence['actual_upstream_files'][0])
            self.assertFalse(evidence['upstream_complete_files_bundled'])
            self.assertIn('source_cache/original.json',evidence['internal_evidence_files_not_bundled'])

    def test_hidden_exposure_is_retained_without_pair_selection(self):
        m=[member('secret:pair_0912','ProMiSE','seq1',['1AAA','2AAA'],'development'),
           member('public:a','CryptoBench','seq2',['1BBB','2BBB']),
           member('public:b','CryptoBench','seq3',['1CCC','2CCC'],domain='2.2')]
        edges,_=connect_members(m)
        public,hidden,clean,restricted,mapping=sanitize(m,edges)
        payload=json.dumps([public,hidden,clean])
        for value in ('secret:pair_0912','1AAA','2AAA'):
            self.assertNotIn(value,payload)
        self.assertEqual(len(hidden),1)
        self.assertTrue(hidden[0]['partition_exposed'])
        self.assertEqual(public[0]['recommended_partition'],'quarantine_exposed_component')
        self.assertEqual(public[1]['recommended_partition'],'heldout_candidate_not_authorized')
        self.assertEqual(verify_records(public+hidden,clean)['heldout_exposure_paths'],0)

    def test_dropping_external_edge_or_relabeling_quarantine_fails(self):
        m=[member('secret','ProMiSE','s1',['1AAA','2AAA'],'development'),
           member('public','CryptoBench','s2',['1BBB','2BBB'])]
        edges,_=connect_members(m);public,hidden,clean,*_=sanitize(m,edges)
        with self.assertRaises(ValueError):verify_records(public+hidden,[])
        bad=copy.deepcopy(public+hidden);bad[0]['recommended_partition']='heldout_candidate_not_authorized'
        with self.assertRaises(ValueError):verify_records(bad,clean)

    def test_homology_does_not_inflate_dependency(self):
        m=[member('a','CryptoBench','s1',['1AAA','2AAA']),member('b','CryptoBench','s2',['1BBB','2BBB'])]
        edges,_=connect_members(m);public,hidden,clean,*_=sanitize(m,edges)
        result=verify_records(public+hidden,clean)
        self.assertEqual(result['homology_components'],1)
        self.assertEqual(result['dependency_groups'],2)

    def test_derived_pair_and_unlicensed_annotations_cannot_escape_filter(self):
        m=[member('old','ProMiSE','s1',['1AAA','2AAA'],'development'),
           member('derived','primary_literature_RCSB','s1',['1AAA','2AAA'],'development'),
           member('p1','CryptoBench','s2',['1BBB','2BBB']),member('p2','CryptoBench','s3',['1CCC','2CCC'])]
        for row in m[2:]:row['domain_keys']=[['SCOP2','2022','unlicensed-key']]
        edges,_=connect_members(m);public,hidden,clean,restricted,*_=sanitize(m,edges)
        self.assertEqual(restricted,{'old','derived'})
        self.assertNotIn('unlicensed-key',json.dumps([public,hidden,clean]))

    def test_version_constraint_blocks_even_if_reported_flag_is_wrong(self):
        m=[member('secret','ProMiSE','s1',['1AAA','2AAA'],'development',domain='1.1'),
           member('public','CryptoBench','s2',['1BBB','2BBB'],domain='2.2')]
        edges,_=connect_members(m);public,hidden,clean,_,mapping=sanitize(m,edges)
        conflict={'member_ids':[mapping['secret'],mapping['public']],
            'homology_component_ids':[r['homology_component_id'] for r in public+hidden]}
        with self.assertRaises(ValueError):verify_records(public+hidden,clean,[conflict])

    def test_inherited_6yeb_panel_is_anonymous_but_paper_named_panel_stays(self):
        m=[member('inherited','literature_gate_supplement','s1',['6YE0','6YEB'],'development'),
           member('paper','literature_gate_supplement','s1',['6YE0','6YE8'],'development')]
        edges,_=connect_members(m);public,hidden,clean,restricted,_=sanitize(m,edges)
        self.assertEqual(restricted,{'inherited'})
        self.assertEqual([r['member_id'] for r in public],['paper'])
        self.assertNotIn('6YEB',json.dumps([public,hidden,clean]))

    def test_visible_domain_missing_edge_cannot_be_hidden_by_changing_group_ids(self):
        m=[member('a','CryptoBench','s1',['1AAA','2AAA'],'development'),
           member('b','CryptoBench','s2',['1BBB','2BBB'])]
        edges,_=connect_members(m);public,_,_,_,_=sanitize(m,edges)
        public[1]['homology_component_id']='invented_isolated_component'
        public[1]['component_contains_exposed']=False
        public[1]['recommended_partition']='heldout_candidate_not_authorized'
        with self.assertRaises(ValueError):verify_records(public,[])

    def test_visible_version_hazard_is_found_without_declared_constraint(self):
        m=[member('dev','CryptoBench','s1',['1AAA','2AAA'],'development'),
           member('test','CryptoBench','s2',['1BBB','2BBB'])]
        m[0]['domain_keys']=[['CATH','putative','1.10.10.10']]
        m[1]['domain_keys']=[['CATH','v4_3_0','1.10.10.10']]
        for row in m:connect_members([row])
        with self.assertRaises(ValueError):sanitize(m,[])


if __name__=='__main__':unittest.main()
