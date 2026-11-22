import copy
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from conformation_grounding import release_r6_driver as driver
from conformation_grounding import release_parallel_expansion as parallel
from conformation_grounding.io import ROOT,dump,read_jsonl,write_jsonl,sha256,load


class R6DriverTests(unittest.TestCase):
    def setUp(self):
        self.temporary=TemporaryDirectory(prefix='r6_driver_test_',dir=ROOT/'datasets')
        self.root=Path(self.temporary.name);self.source=self.root/'queue';self.dataset=self.root/'output'
        self.histories=[self.root/'history_r4',self.root/'history_r5']
        for i,root in enumerate(self.histories):
            sequence='A'*(50+i);group=hashlib.sha256(sequence.encode()).hexdigest()
            write_jsonl(root/'data_manifest/pilot_manifest.jsonl',[{'sequence':sequence,'sequence_group_id':group}])
            raw=root/'structures/raw'/f'{i+1}ZZZ.cif';raw.parent.mkdir(parents=True);raw.write_text('raw fixture '+str(i),encoding='utf8')
            dump(raw.with_suffix('.cif.source.json'),{'sha256':sha256(raw),'url':'fixture'})
            dump(root/'dataset.lock.json',{'files':{p.relative_to(root).as_posix():sha256(p) for p in root.rglob('*') if p.is_file()}})
        self.queue=[{'candidate_id':identifier*64,'source':'PDB_direct','source_group':'g'+identifier,
            'pdb_A':a,'pdb_B':b,'reference_A':{'kind':'auth','chain':'A','label_chain':'A'},
            'reference_B':{'kind':'auth','chain':'A','label_chain':'A'}}
            for identifier,a,b in [('b','3ZZZ','4ZZZ'),('a','1ZZZ','2ZZZ')]]
        write_jsonl(self.source/'candidates.jsonl',self.queue)
        dump(self.source/'protocol.json',{'protocol':{'seed':parallel.legacy.SEED,'target_new_pairs':75}})
        dump(self.source/'summary.json',{'frozen':True})
        dump(self.source/'candidates.lock.json',{'files':{p.name:sha256(p) for p in self.source.iterdir()}})

    def tearDown(self):self.temporary.cleanup()

    def initialize(self):
        with patch.object(driver,'HISTORY_ROOTS',tuple(self.histories)):
            return driver.initialize(self.source,self.dataset)

    def test_frozen_queue_order_is_preserved_even_when_last_candidate_is_cached(self):
        result=self.initialize();order=load(self.dataset/'parallel_execution/frozen_order.json')
        self.assertEqual(result['target'],75)
        self.assertEqual(order['candidate_ids'],['b'*64,'a'*64])
        self.assertEqual(order['initial_cache_pdb_ids'],['1ZZZ','2ZZZ'])
        self.assertEqual(sha256(self.source/'candidates.jsonl'),sha256(self.dataset/'data_manifest/candidates.jsonl'))
        driver.verify_contract(self.dataset)
        write_jsonl(self.dataset/'data_manifest/candidates.jsonl',list(reversed(self.queue)))
        with self.assertRaisesRegex(ValueError,'execution_contract_file_changed'):driver.verify_contract(self.dataset)

    def test_r4_r5_canonical_sequences_are_in_runtime_historical_exclusion(self):
        old,records,_=driver.historical_inputs(driver.HISTORY_ROOTS,{})
        for name in ('rcsb_release_20261025','rcsb_release_v3_20261025'):
            path=ROOT/'datasets'/name/'data_manifest/pilot_manifest.jsonl'
            rows=read_jsonl(path)
            self.assertTrue({r['sequence_group_id'] for r in rows}<=old)
            self.assertIn(path.relative_to(ROOT).as_posix(),{r['path'] for r in records})
        root=ROOT/'datasets/rcsb_release_v3_20261025';pair=read_jsonl(root/'data_manifest/pilot_manifest.jsonl')[0]
        candidate=pair['source_candidate']
        paths=[root/'structures/raw'/f'{candidate["pdb_"+s]}.cif' for s in ('A','B')]
        result=parallel.analyze_candidate(candidate,paths,load(root/'protocol.json')['configuration'],old)
        self.assertEqual((result['status'],result['reason']),('rejected','previously_used_exact_sequence'))

    def test_pinned_cache_requires_source_and_copy_hashes(self):
        self.initialize();records=load(self.dataset/'parallel_execution/verified_cache.json')
        path=driver.get_structure(self.dataset,'1ZZZ',records,False)
        self.assertEqual(sha256(path),records['1ZZZ']['sha256'])
        path.write_text('changed local cache',encoding='utf8')
        with self.assertRaisesRegex(ValueError,'local_cache_hash_mismatch'):
            driver.get_structure(self.dataset,'1ZZZ',records,False)
        source=ROOT/records['2ZZZ']['path'];source.write_text('changed pinned cache',encoding='utf8')
        with self.assertRaisesRegex(ValueError,'pinned_cache_changed'):
            driver.get_structure(self.dataset,'2ZZZ',records,False)

    def test_original_canonical_sequence_and_cache_lock_tampering_are_rejected(self):
        manifest=self.histories[0]/'data_manifest/pilot_manifest.jsonl'
        rows=read_jsonl(manifest);rows[0]['sequence']='C'*50;write_jsonl(manifest,rows)
        with self.assertRaisesRegex(ValueError,'historical_manifest_changed'):
            driver.historical_inputs(self.histories,{})

    def test_recovery_replays_once_and_restores_uncheckpointed_artifacts(self):
        self.initialize();parallel.load_transaction_state(self.dataset)
        normalized={'pair_id':'r6_pair_0001','coordinates_A':{'1':[1.,2.,3.]}}
        normal=self.dataset/'structures/normalized/r6_pair_0001.json';dump(normal,normalized);digest=sha256(normal);normal.unlink()
        raw=self.dataset/'structures/raw/3ZZZ.cif';raw.parent.mkdir(parents=True);raw.write_text('committed',encoding='utf8')
        entry={'pair_id':'r6_pair_0001','source_group':'gb','sequence_group_id':'f'*64,'normalized_sha256':digest,
            'raw_A':'structures/raw/3ZZZ.cif','raw_B':'structures/raw/3ZZZ.cif','raw_sha256_A':sha256(raw),'raw_sha256_B':sha256(raw)}
        payload={'entry':entry,'normalized':normalized,'mapping':{'A':{'1':{'auth_seq_id':'2'}}},
            'labels':[{'question_id':'r6_pair_0001_q01'}],'evidence':[],'controls':[]}
        parallel.atomic_json(self.dataset/'parallel_execution/events/event_00000001.json',
            {'record':{'candidate_id':'b'*64,'source_group':'gb','status':'accepted','pair_id':'r6_pair_0001'},'accepted':payload})
        for relative in parallel.STATE_FILES.values():(self.dataset/relative).write_text('incomplete checkpoint',encoding='utf8')
        first,count=driver.validate_recovery(self.dataset,set());second,again=driver.validate_recovery(self.dataset,set())
        self.assertEqual(first,second);self.assertEqual((count,again),(1,1));self.assertEqual(len(first['pairs']),1)
        self.assertEqual(sha256(normal),digest)
        with self.assertRaisesRegex(ValueError,'recovered_sequence_duplication'):
            driver.validate_recovery(self.dataset,{'f'*64})
        dump(self.dataset/'mapping/r6_pair_0001.json',{})
        with self.assertRaisesRegex(ValueError,'committed_mapping_changed'):
            driver.validate_recovery(self.dataset,set())

    def test_run_uses_existing_parallel_science_and_restores_hooks_on_failure(self):
        self.initialize();original=parallel.historical_sequences;original_cache=parallel.legacy.cache_paths
        def stopped(dataset,order,workers,prefix,target,network):
            self.assertEqual((prefix,target),('r6',75))
            self.assertEqual(parallel.historical_sequences(),set(load(dataset/'parallel_execution/historical_sequences.json')))
            self.assertEqual(list(load(order)['candidate_ids']),['b'*64,'a'*64])
            self.assertEqual(set(parallel.legacy.cache_paths()),{'1ZZZ','2ZZZ'})
            raise RuntimeError('controlled stop before computation')
        with patch.object(parallel,'run',side_effect=stopped):
            with self.assertRaisesRegex(RuntimeError,'controlled stop'):driver.run(self.dataset,network=False)
        self.assertIs(parallel.historical_sequences,original);self.assertIs(parallel.legacy.cache_paths,original_cache)


if __name__=='__main__':unittest.main()
