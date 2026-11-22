import copy,json,unittest
from conformation_grounding.io import read_jsonl,dump,sha256,ROOT
from evaluation.pocket_qa_packet_20261114 import EXP
from evaluation.score_pocket_qa_20261114 import score

class ScoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.requests=read_jsonl(EXP/'requests.jsonl');cls.targets=read_jsonl(EXP/'targets_private.jsonl')
    def result(self,i,value=None,raw=None):
        r,t=self.requests[i],self.targets[i]
        return score(r,t,dict(raw_response=raw if raw is not None else json.dumps(t['expected'] if value is None else value),output_tokens=100))
    def test_oracle_and_missing_denominators(self):
        for i in range(18):
            self.assertTrue(self.result(i)['complete_answer_correct'])
            self.assertFalse(score(self.requests[i],self.targets[i],None)['complete_answer_correct'])
    def test_forged_types_and_extra_key(self):
        for key,value in [('reachable_A',True),('volume_A','104.125'),('aperture_A',float('nan')),('extra',1)]:
            target=copy.deepcopy(self.targets[0]['expected']);target[key]=value
            self.assertFalse(self.result(0,target)['complete_answer_correct'])
    def test_missing_B_preserves_known_A(self):
        i=5;target=copy.deepcopy(self.targets[i]['expected']);self.assertIsNone(target['volume_B'])
        target['volume_A']=None;self.assertFalse(self.result(i,target)['complete_answer_correct'])
    def test_duplicate_json_key_and_prose(self):
        for raw in ('{"more_open":"A","more_open":"A"}','Answer: '+json.dumps(self.targets[0]['expected'])):
            self.assertFalse(self.result(0,raw=raw)['json_valid'])
    def test_volume_tolerance_boundary(self):
        target=copy.deepcopy(self.targets[0]['expected']);v=target['volume_A'];target['volume_A']=v+max(1,.02*v)
        self.assertTrue(self.result(0,target)['complete_answer_correct']);target['volume_A']+=.001
        self.assertFalse(self.result(0,target)['complete_answer_correct'])

if __name__=='__main__':
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(ScoreTests))
    assert result.wasSuccessful()
    dump(ROOT/'review/remaining_tasks_20261114/pocket_qa_scoring_validation.json',dict(passed=True,tests=result.testsRun,
        truth_roundtrips=18,model_generations=0,scorer_sha256=sha256(ROOT/'evaluation/score_pocket_qa_20261114.py'),
        requests_sha256=sha256(EXP/'requests.jsonl'),targets_sha256=sha256(EXP/'targets_private.jsonl')))
