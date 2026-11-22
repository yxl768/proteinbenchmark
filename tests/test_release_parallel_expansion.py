import json
from pathlib import Path
import tempfile
import unittest
from conformation_grounding.release_parallel_expansion import apply_event,replace_ids,load_transaction_state,atomic_json,STATE_FILES,PENDING
from conformation_grounding.io import dump,sha256,write_jsonl

class ParallelTransactionTests(unittest.TestCase):
 def setUp(self):
  self.temp=tempfile.TemporaryDirectory(prefix='parallel_tx_',dir=Path(__file__).resolve().parents[1]/'review')
  self.root=Path(self.temp.name)
  dump(self.root/'protocol.json',{'frozen':True})
  for name in STATE_FILES.values():write_jsonl(self.root/name,[])
 def tearDown(self):self.temp.cleanup()
 def test_only_placeholder_prefix_is_replaced(self):
  value={'question_id':PENDING+'_q01','nested':[PENDING,'keep_'+PENDING],3:0}
  result=replace_ids(value,'r5_pair_0001')
  self.assertEqual(result['question_id'],'r5_pair_0001_q01')
  self.assertEqual(result['nested'],['r5_pair_0001','keep_'+PENDING]);self.assertEqual(result[3],0)
 def test_rejected_event_does_not_add_labels_or_pairs(self):
  state={k:[] for k in STATE_FILES};apply_event(state,{'record':{'status':'rejected'}})
  self.assertEqual(len(state['audit']),1);self.assertEqual(state['pairs'],[]);self.assertEqual(state['labels'],[])
 def test_recovery_replays_committed_event_once(self):
  _,n=load_transaction_state(self.root);self.assertEqual(n,0)
  event={'record':{'candidate_id':'c1','status':'rejected','reason':'no_clear_contact_change'}}
  atomic_json(self.root/'parallel_execution/events/event_00000001.json',event)
  first,n=load_transaction_state(self.root);second,m=load_transaction_state(self.root)
  self.assertEqual(n,1);self.assertEqual(m,1);self.assertEqual(first,second);self.assertEqual(len(first['audit']),1)
 def test_partial_event_is_not_committed(self):
  load_transaction_state(self.root)
  p=self.root/'parallel_execution/events/event_00000001.json.part';p.parent.mkdir();p.write_text('{')
  state,n=load_transaction_state(self.root);self.assertEqual(n,0);self.assertEqual(state['audit'],[])
 def test_original_protocol_drift_fails_closed(self):
  load_transaction_state(self.root);dump(self.root/'protocol.json',{'frozen':False})
  with self.assertRaisesRegex(ValueError,'protocol changed'):load_transaction_state(self.root)
 def test_missing_event_gap_fails_closed(self):
  load_transaction_state(self.root);atomic_json(self.root/'parallel_execution/events/event_00000002.json',{'record':{}})
  with self.assertRaisesRegex(ValueError,'Non-contiguous'):load_transaction_state(self.root)
 def test_accepted_event_recovers_artifacts_and_labels(self):
  load_transaction_state(self.root)
  normalized={'pair_id':'r5_pair_0001','coordinates_A':{'1':[1.,2.,3.]}}
  file=self.root/'structures/normalized/r5_pair_0001.json';dump(file,normalized);digest=sha256(file);file.unlink()
  payload={'entry':{'pair_id':'r5_pair_0001','normalized_sha256':digest},'labels':[{'question_id':'r5_pair_0001_q01'}],
   'evidence':[],'controls':[],'normalized':normalized,'mapping':{'A':{'1':{'auth_seq_id':'2'}}}}
  atomic_json(self.root/'parallel_execution/events/event_00000001.json',{'record':{'candidate_id':'c','status':'accepted'},'accepted':payload})
  state,n=load_transaction_state(self.root)
  self.assertEqual(n,1);self.assertEqual(sha256(file),digest);self.assertEqual(len(state['labels']),1)
  self.assertTrue((self.root/'mapping/r5_pair_0001.json').exists())

if __name__=='__main__':unittest.main()
