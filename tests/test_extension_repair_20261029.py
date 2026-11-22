import base64
import importlib.util
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from conformation_grounding.device_audit_20261029 import device_metadata
from conformation_grounding.io import ROOT, dump, read_jsonl, write_jsonl
from conformation_grounding.extension_runner_20261027 import digest


class ModelWithoutDispatchMap:
    def parameters(self): return iter([SimpleNamespace(device='cuda:0')])
    def buffers(self): return iter([])


class DeviceAuditTests(unittest.TestCase):
    def budget_helper(self):
        spec=importlib.util.spec_from_file_location('repair_budget_test',ROOT/'cluster/extension_budget_check_20261027.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        return module

    def ledger(self,helper):
        history=sorted(helper.HISTORY)
        rows=[f'{job}|historical|COMPLETED|{17437 if i==0 else 1}|gres/gpu=1|gres/gpu=1|60|' for i,job in enumerate(history)]
        rows.append('20447425|pb_formal_coordinates_20261027|FAILED|272|gres/gpu:tesla=1|gres/gpu:tesla=1|385|')
        return rows

    def test_failed_job_is_included_in_retry_budget(self):
        helper=self.budget_helper()
        with tempfile.TemporaryDirectory(dir=ROOT/'review') as temp,patch.dict(helper.os.environ,{'USER':'test','SLURM_JOB_ID':'100000000'}),patch.object(helper.subprocess,'check_output',return_value='\n'.join(self.ledger(helper))):
            output=Path(temp)/'accounting.json';helper.check(1,23100,output)
            report=json.loads(output.read_text())
            self.assertEqual(report['total_GPU_seconds_actual_or_reserved'],40815)
            self.assertTrue(report['passed'])

    def test_active_reservations_block_overspending(self):
        helper=self.budget_helper();rows=self.ledger(helper)
        rows.append('99999999|pb_strong_profile|PENDING|0||gres/gpu=2|100|')
        with tempfile.TemporaryDirectory(dir=ROOT/'review') as temp,patch.dict(helper.os.environ,{'USER':'test','SLURM_JOB_ID':'100000000'}),patch.object(helper.subprocess,'check_output',return_value='\n'.join(rows)):
            output=Path(temp)/'accounting.json'
            with self.assertRaisesRegex(ValueError,'budget'):helper.check(1,23100,output)
            self.assertFalse(json.loads(output.read_text())['passed'])

    def test_missing_dispatch_metadata_reports_observed_device(self):
        value=device_metadata(ModelWithoutDispatchMap())
        self.assertIsNone(value['device_map'])
        self.assertEqual(value['device_map_source'],'unavailable')
        self.assertEqual(value['parameter_devices'],['cuda:0'])

    def test_dispatch_map_is_preserved_with_mixed_devices(self):
        model=ModelWithoutDispatchMap();model.hf_device_map={'a':0,'b':'cpu'}
        model.parameters=lambda:iter([SimpleNamespace(device='cuda:0'),SimpleNamespace(device='cpu')])
        value=device_metadata(model)
        self.assertEqual(value['device_map'],{'a':'0','b':'cpu'})
        self.assertEqual(value['parameter_devices'],['cpu','cuda:0'])

    def test_none_dispatch_map_and_buffer_device_are_recorded(self):
        model=ModelWithoutDispatchMap();model.hf_device_map=None
        model.buffers=lambda:iter([SimpleNamespace(device='cuda:1')])
        value=device_metadata(model)
        self.assertIsNone(value['device_map'])
        self.assertEqual(value['buffer_devices'],['cuda:1'])

    def test_repaired_frozen_execute_reaches_inference_and_completion(self):
        source=ROOT/'deliverables/formal_coordinates_20261029_v3/conformation_grounding/extension_runner_20261027.py'
        spec=importlib.util.spec_from_file_location('conformation_grounding.repair_runner_test',source)
        runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)
        calls=[]
        class Backend:
            def __init__(self,args):
                self.model=ModelWithoutDispatchMap();self.metadata={'test_backend':True}
            def __call__(self,prompt):
                calls.append(prompt);return '{"answer":"test"}',{'output_tokens':5}
        factory=SimpleNamespace(from_pretrained=lambda *a,**k:SimpleNamespace())
        transformers=SimpleNamespace(AutoConfig=factory,AutoTokenizer=factory,AutoProcessor=factory)
        import hashlib
        with tempfile.TemporaryDirectory(dir=ROOT/'review') as temp:
            root=Path(temp)
            rows=[{'request_id':s,'question_id':'q','condition':'coordinates','state':s,'pool':'main_heldout',
                'prompt':s,'prompt_sha256':hashlib.sha256(s.encode()).hexdigest()} for s in ('A','B')]
            write_jsonl(root/'requests.jsonl',rows);dump(root/'expected.json',{'files':{}})
            dump(root/'packet.lock.json',{'files':{},'source_plan_sha256':'test','max_input_tokens':4096,'max_new_tokens':512,
                'runs':{'r':{'pool':'main_heldout','conditions':['coordinates'],'cohort':'full',
                    'request_ids':['A','B'],'checkpoint_manifest':'expected.json'}}})
            with patch.dict(sys.modules,{'transformers':transformers}),patch.object(runner,'HFBackend',Backend),patch.object(runner,'token_count',return_value=8),patch.object(runner,'verify_checkpoint',return_value={'checkpoint_identity_sha256':'test'}):
                runner.execute(root,'r',root/'model',20)
                runner.execute(root,'r',root/'model',20)
            self.assertEqual(calls,['A','B'])
            output=root/'runs/r'
            self.assertEqual(len(read_jsonl(output/'responses.jsonl')),2)
            self.assertTrue(json.loads((output/'completion.json').read_text())['completed'])
            self.assertIsNone(json.loads((output/'runtime.json').read_text())['device_map'])

    def test_installer_reconstructs_exact_packet_and_rejects_tampering(self):
        path=ROOT/'deliverables/repair_formal_20261029.py'
        spec=importlib.util.spec_from_file_location('repair_installer_test',path)
        installer=importlib.util.module_from_spec(spec);spec.loader.exec_module(installer)
        old=(ROOT/'deliverables/formal_coordinates_20261027_v2.zip').read_bytes()
        overlay=base64.b64decode(installer.OVERLAY_B64)
        members=installer.materialize(old,overlay)
        packet=ROOT/'deliverables/formal_coordinates_20261029_v3'
        for name,data in members.items():self.assertEqual(data,(packet/name).read_bytes(),name)
        with self.assertRaises(ValueError):installer.materialize(old+b'bad',overlay)
        with self.assertRaises(ValueError):installer.materialize(old,overlay+b'bad')


if __name__=='__main__':unittest.main()
