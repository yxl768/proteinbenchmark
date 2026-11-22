"""CPU contract tests. Mock tensors are test fixtures, never experimental observations."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
from conformation_grounding import week3_native_20261029 as native
from conformation_grounding.week3_native_backend_20261029 import NativeBase
from conformation_grounding.io import ROOT,dump,load,read_jsonl,sha256


def record(shape,key):
    return {'shape':shape,'dtype':'torch.float32','sha256':hashlib.sha256(key.encode()).hexdigest()}


class MockNative:
    """Deterministic interface fixture, without torch/models/GPU/accuracy claims."""
    def __init__(self,packet):
        self.packet=packet;self.seen=set()
        manifest=load(packet/'native_assets_expected.json')['files']
        self.metadata={'model_class':'native_Prot2Chat_Llama_8B_9ProteinMPNN_adapter','dtype':'torch.float32',
            'git_commit':'c6817c855cdae60074577425e4733f3219c634c2','hf_revision':'4fc1786068e775cb1bf176521932ab42c55724f2',
            'torch':'mock','transformers':'mock','peft':'mock','mock_test_only':True,
            'demo_source_sha256':manifest['upstream/prot2chat/demo.py']['sha256'],
            'preprocess_source_sha256':manifest['upstream/prot2chat/preprocess.py']['sha256']}
        self.model=SimpleNamespace(parameters=lambda:[SimpleNamespace(device='cuda:0')],buffers=lambda:[])
        self.token_record=load(packet/'runs'/native.NAME/'preflight.json')['tokens'][0]['text_input_ids']
        self.plans={}
        for item in load(packet/'encoder_audit_inputs.json')['structures']:
            original=item['transport']['pdb_sha256']
            for variant,tr in item['variants'].items():self.plans[tr['pdb_sha256']]=(original,variant)

    def audit_structure(self,tr):
        digest=tr['pdb_sha256'];original,variant=self.plans.get(digest,(digest,'original'))
        coord_key=original+('/se3' if variant=='se3' else '')
        length=tr['sequence_length'];encoders=[]
        for index in range(1,10):
            values=copy.deepcopy(tr['expected_tensors']['common'])
            values['random_order']=record([1,length],'random_order')
            values['coordinates']=tr['expected_tensors']['backbone_coordinates' if index<=6 else 'ca_coordinates']
            encoders.append({'encoder':index,'tensors':values})
        value={'pdb_sha256':digest,'cache_hit':digest in self.seen,'actual_encoder_inputs':encoders,
            'encoder_feature_shape':[1,length,1152],'encoder_feature_sha256':hashlib.sha256(original.encode()).hexdigest()}
        self.seen.add(digest);return value

    def __call__(self,prompt,tr=None):
        usage={'text_input_ids':self.token_record,'input_tokens':3,'input_truncation':False,'structure_tokens':0}
        if tr:usage.update(self.audit_structure(tr));usage.update(structure_tokens=256,adapter_feature=record([1,256,4096],prompt))
        return json.dumps({'abstain':True,'answer':None,'confidence':0,'evidence':{'distance_angstrom':None}}),usage


class NativeContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.top=tempfile.TemporaryDirectory();cls.template=Path(cls.top.name)/'template'
        native.build(out=cls.template)
    @classmethod
    def tearDownClass(cls):cls.top.cleanup()

    def setUp(self):
        import shutil
        self.temp=tempfile.TemporaryDirectory();self.base=Path(self.temp.name)
        self.packet=self.base/'packet';shutil.copytree(self.template,self.packet)
        self.assets=self.base/'assets';self.assets.mkdir();(self.assets/'mock_weight').write_bytes(b'unit test only')
        manifest={'files':{'mock_weight':{'bytes':14,'sha256':sha256(self.assets/'mock_weight')}}}
        for rel in ('upstream/prot2chat/demo.py','upstream/prot2chat/preprocess.py'):
            path=self.assets/rel;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(b'mock')
            manifest['files'][rel]={'bytes':4,'sha256':sha256(path)}
        env=patch.dict('os.environ',{'SLURM_JOB_ID':'999999'});env.start();self.addCleanup(env.stop)
        dump(self.packet/'native_assets_expected.json',manifest)
        lock=load(self.packet/'packet.lock.json');lock['files']['native_assets_expected.json']=sha256(self.packet/'native_assets_expected.json');dump(self.packet/'packet.lock.json',lock)
        self.tokenizer=lambda path:lambda text,return_tensors=None:{'input_ids':[1,2,3]}
        native.preflight(self.packet,self.assets,self.tokenizer)
        self.factory=lambda args:MockNative(self.packet)
    def tearDown(self):self.temp.cleanup()

    def test_inventory_controls_and_geometry(self):
        spec,rows=native.verify(self.packet)
        self.assertEqual(len(rows),20);self.assertEqual(len({r['pair_id'] for r in rows.values()}),1)
        audits=load(self.packet/'encoder_audit_inputs.json')['structures']
        self.assertEqual(len(audits),10);self.assertEqual(sum(x['split']=='quarantine_exposed_component' for x in audits),1)
        for r in rows.values():
            self.assertNotIn('answer',r)
            if r['condition']=='native_se3':
                peer=next(x for x in rows.values() if x['condition']=='native_structure' and x['question_id']==r['question_id'] and x['state']==r['state'])
                self.assertEqual(peer['prompt'],r['prompt']);self.assertNotEqual(peer['transport']['pdb_sha256'],r['transport']['pdb_sha256'])
            if r['condition']=='native_replaced':
                peer=next(x for x in rows.values() if x['condition']=='native_structure' and x['question_id']==r['question_id'] and x['state']!=r['state'])
                self.assertEqual(peer['transport'],r['transport'])

    def test_complete_resume_no_model_and_import(self):
        result=native.execute(self.packet,self.assets,100,self.factory)
        self.assertTrue(result['completed'])
        native.execute(self.packet,self.assets,100,lambda _:self.fail('Completed resume loaded model'))
        native.export(self.packet)
        report=native.import_results(self.packet,self.packet/'results.zip',self.packet/'results.manifest.json',self.base/'returned',sha256(self.packet/'results.zip'))
        self.assertTrue(report['audit_completed']);self.assertEqual(report['real_audited_structures'],10)
        self.assertFalse(report['primary_paper_result']);self.assertEqual(report['scored_development_pairs'],1)
        self.assertEqual(report['metrics']['sequence_only']['status'],'completed')
        self.assertEqual(report['metrics']['sequence_only']['abstain_rate'],1)

    def test_partial_audit_cannot_fake_completed_resume(self):
        native.execute(self.packet,self.assets,100,self.factory)
        path=self.packet/'runs'/native.NAME/'encoder_audit.json';audit=load(path);audit['structures'].pop();dump(path,audit)
        with self.assertRaisesRegex(ValueError,'falsely claims'):native.execute(self.packet,self.assets,100,self.factory)

    def test_bad_cache_and_tensor_replacement_rejected(self):
        native.execute(self.packet,self.assets,100,self.factory)
        path=self.packet/'runs'/native.NAME/'encoder_audit.json';audit=load(path)
        audit['structures'][0]['observations']['repeat']['encoder_feature_sha256']='a'*64
        with self.assertRaisesRegex(ValueError,'cache'):native.check_audit(self.packet,audit)
        audit=load(path);row=audit['structures'][0]
        row['observations']['se3']['actual_encoder_inputs']=copy.deepcopy(row['observations']['original']['actual_encoder_inputs'])
        with self.assertRaisesRegex(ValueError,'contract|SE3'):native.check_audit(self.packet,audit)

    def test_cpu_preflight_and_mutated_assets(self):
        report=load(self.packet/'runs'/native.NAME/'preflight.json')
        self.assertFalse(report['model_weights_loaded']);self.assertTrue(report['no_truncation'])
        (self.assets/'mock_weight').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'Assets changed'):native.execute(self.packet,self.assets,100,self.factory)

    def test_context_overflow_is_rejected(self):
        with self.assertRaisesRegex(ValueError,'Context overflow'):
            native.preflight(self.packet,self.assets,lambda path:lambda text,return_tensors=None:{'input_ids':list(range(5000))})

    def test_budget_stops_without_completion_claim(self):
        with patch.object(native.time,'monotonic',side_effect=lambda:next(self.ticks)):
            self.ticks=iter([0]+[200]*30)
            result=native.execute(self.packet,self.assets,100,self.factory)
        self.assertFalse(result['completed']);self.assertEqual(result['attempt_records'],0)
        self.assertFalse((self.packet/'runs'/native.NAME/'completion.json').exists())

    def test_archive_tamper_rejected(self):
        native.execute(self.packet,self.assets,100,self.factory);native.export(self.packet)
        path=self.packet/'results.zip';path.write_bytes(path.read_bytes()+b'x')
        with self.assertRaisesRegex(ValueError,'archive identity'):native.import_results(self.packet,path,self.packet/'results.manifest.json',self.base/'returned',sha256(self.packet/'results.zip'))

    def test_resume_retains_prior_gpu_sessions(self):
        from conformation_grounding.io import write_jsonl
        native.execute(self.packet,self.assets,100,self.factory)
        directory=self.packet/'runs'/native.NAME
        records=read_jsonl(directory/'responses.jsonl');write_jsonl(directory/'responses.jsonl',records[:-1])
        with patch.dict('os.environ',{'SLURM_JOB_ID':'999998'}):native.execute(self.packet,self.assets,100,self.factory)
        runtime=load(directory/'runtime.json');self.assertEqual(len(runtime['sessions']),2)
        records=read_jsonl(directory/'responses.jsonl')
        self.assertEqual(records[0]['slurm_job_id'],'999999');self.assertEqual(records[-1]['slurm_job_id'],'999998')
        native.check_sessions(records,load(directory/'encoder_audit.json'),runtime)
        records[0]['session_id']='fake'
        with self.assertRaisesRegex(ValueError,'session'):native.check_sessions(records,load(directory/'encoder_audit.json'),runtime)

    def test_runtime_and_actual_text_identity_required(self):
        native.execute(self.packet,self.assets,100,self.factory)
        directory=self.packet/'runs'/native.NAME
        spec,mapping=native.verify(self.packet);config=native.configuration(self.packet,spec)
        rows=read_jsonl(directory/'responses.jsonl');pre=load(directory/'preflight.json')
        changed=copy.deepcopy(rows);changed[0]['prediction']['abstain']=False
        with self.assertRaisesRegex(ValueError,'raw response'):native.check_responses(mapping,config,changed,pre)
        rows[0]['usage']['text_input_ids']['sha256']='a'*64
        with self.assertRaisesRegex(ValueError,'text tokens'):native.check_responses(mapping,config,rows,pre)
        runtime=load(directory/'runtime.json');runtime['backend']['dtype']='torch.float16'
        with self.assertRaisesRegex(ValueError,'precision'):native.check_runtime(runtime,self.packet,config)
        (directory/'runtime.json').unlink();native.export(self.packet)
        with self.assertRaises(KeyError):native.import_results(self.packet,self.packet/'results.zip',self.packet/'results.manifest.json',self.base/'returned',sha256(self.packet/'results.zip'))

    def test_actual_tensor_hash_is_not_pdb_hash(self):
        class Tensor:
            def __init__(self,data):self.data=np.array(data,dtype=np.float32);self.shape=self.data.shape;self.dtype='float32'
            def detach(self):return self
            def contiguous(self):return self
            def cpu(self):return self
            def numpy(self):return self.data
        backend=NativeBase.__new__(NativeBase);backend.current_inputs=[]
        inputs=tuple(Tensor([i]) for i in range(7));backend._capture(1)(None,inputs)
        first=backend.current_inputs[0]['tensors']['coordinates']['sha256']
        backend._capture(1)(None,(Tensor([99]),)+inputs[1:])
        second=backend.current_inputs[1]['tensors']['coordinates']['sha256']
        self.assertNotEqual(first,second)
        self.assertEqual(backend.current_inputs[0]['tensors']['sequence'],backend.current_inputs[1]['tensors']['sequence'])
        with self.assertRaisesRegex(ValueError,'signature'):backend._capture(1)(None,inputs[:6])

if __name__=='__main__':unittest.main()
