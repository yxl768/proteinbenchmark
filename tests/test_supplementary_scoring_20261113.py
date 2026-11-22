"""Grader validation only. Synthetic oracle strings are never model generations."""
import copy
import json
import unittest
from conformation_grounding.io import ROOT, read_jsonl
from evaluation.remaining_qa_packet_20261111 import build_question
from evaluation.score_remaining_qa_20261113 import score_row, witness_ok
from evaluation.score_e6_20261113 import score_row as e6_score
from evaluation.supplementary_metrics_20261113 import strict_object, near, describe
from cluster.e6_train_20261111 import target as e6_target, move_input


def oracle(target):
    result = {}; side = target['side']
    for s in ([side] if side else ['A', 'B']):
        suffix = '' if side else '_' + s
        absent = target['condition'] == 'sequence' or (target['condition'] == 'missing' and s == 'B')
        result['distance' + suffix] = None if absent else target['states'][s]['distance']
        result['witness' + suffix] = None if absent else target['states'][s]['witness']
        if target['task'] != 'gate':
            result['answer' + suffix] = 'insufficient_evidence' if absent else target['states'][s]['answer']
    if not side: result['change'] = 'insufficient_evidence' if target['insufficient'] else target['change']
    return result


class GraderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.requests = read_jsonl(ROOT / 'experiments/remaining_qa_20261111/requests.jsonl')
        cls.targets = {r['request_id']: r for r in read_jsonl(ROOT / 'experiments/remaining_qa_20261111/targets_private.jsonl')}

    def test_all_frozen_oracles_and_missing_outputs(self):
        for req in self.requests:
            target = self.targets[req['request_id']]
            response = dict(raw_response=json.dumps(oracle(target)), output_tokens=80)
            with self.subTest(task=req['task'], condition=req['condition'], request=req['request_id']):
                self.assertTrue(score_row(req, target, response)['complete_answer_correct'])
                self.assertFalse(score_row(req, target, None)['complete_answer_correct'])

    def test_json_and_numeric_spoofs(self):
        for text in ('{"x":1,"x":2}', '{"x":NaN}', '```json\n{}\n```', '{} extra', '[]'):
            with self.assertRaises(ValueError): strict_object(text)
        self.assertFalse(near(True, 1, .1))
        self.assertFalse(near(float('inf'), 1, .1))

    def test_atcase_full_copy_queries(self):
        exp=ROOT/'experiments/atcase_qa_20261113'
        targets={r['request_id']:r for r in read_jsonl(exp/'targets_private.jsonl')}
        requests=read_jsonl(exp/'requests.jsonl')
        self.assertEqual(len(requests),80)
        for req in requests:
            truth=targets[req['request_id']]
            if req['condition']=='paired':
                for side in ('A','B'):
                    self.assertEqual([len(g) for g in truth['visible'][side]['query_groups']],[6,6])
            response=dict(raw_response=json.dumps(oracle(truth)),output_tokens=80)
            self.assertTrue(score_row(req,truth,response)['complete_answer_correct'])

    def test_missing_state_does_not_erase_visible_state(self):
        req = next(r for r in self.requests if r['task'] == 'heavyatom' and r['condition'] == 'missing')
        truth = self.targets[req['request_id']]; response = oracle(truth)
        response['answer_A'] = 'insufficient_evidence'
        scored = score_row(req, truth, dict(raw_response=json.dumps(response), output_tokens=80))
        self.assertTrue(scored['change_correct'])
        self.assertFalse(scored['labels_correct'])
        response = oracle(truth); response['distance_B'] = 0
        self.assertFalse(score_row(req, truth, dict(raw_response=json.dumps(response), output_tokens=80))['distances_correct'])

    def test_tied_minimum_witness_and_nonminimum_rejection(self):
        target = dict(task='heavyatom', condition='paired', side=None,
                      states={'A': {'distance': 3.}}, visible={'A': {
                          'query_groups': [['1:C1', '1:C2'], ['2:C']],
                          'coordinates': {'1:C1': [0, 0, 0], '1:C2': [0, 0, 6], '2:C': [0, 0, 3]}}})
        self.assertTrue(witness_ok(['2:C', '1:C2'], target, 'A'))
        target['visible']['A']['coordinates']['1:C2'] = [0, 0, 7]
        self.assertFalse(witness_ok(['1:C2', '2:C'], target, 'A'))
        self.assertFalse(witness_ok(['1:C1', '1:C2'], target, 'A'))

    def test_swap_targets_are_recomputed_not_reused(self):
        qs = read_jsonl(ROOT / 'experiments/remaining_qa_20261111/questions_private.jsonl')
        q = next(r for r in qs if r['task'] == 'heavyatom' and r['change'] in ('gained', 'lost'))
        _, a = build_question(q, 'paired'); _, b = build_question(q, 'swapped')
        self.assertEqual(a['states']['A']['distance'], b['states']['B']['distance'])
        self.assertEqual({'gained': 'lost', 'lost': 'gained'}[a['change']], b['change'])

    def test_e6_all_oracles_and_renumbered_evidence(self):
        truth = {r['question_id']: r for r in read_jsonl(ROOT / 'experiments/e6_adapter_20261111/evaluation_targets_private.jsonl')}
        for req in read_jsonl(ROOT / 'experiments/e6_adapter_20261111/evaluation_requests.jsonl'):
            q = truth[req['question_id']]; condition = req['condition']; data = q['input']
            if condition in ('se3', 'renumber'): data = move_input(data, motion=condition == 'se3', renumber=condition == 'renumber')
            side = condition[-1] if condition.startswith('single_') else None
            response = dict(raw_response=json.dumps(e6_target(q, data, side)), output_tokens=90)
            self.assertTrue(e6_score(req, q, response)['complete_answer_correct'])
            if condition == 'renumber':
                wrong = dict(raw_response=json.dumps(e6_target(q, q['input'], side)), output_tokens=90)
                self.assertFalse(e6_score(req, q, wrong)['witnesses_correct'])

    def test_group_macro_and_small_sample_interval(self):
        rows = [dict(group='a', good=True)] * 10 + [dict(group='b', good=False)]
        result = describe(rows, 'good')
        self.assertEqual(result['group_macro'], .5)
        self.assertIsNone(result['group_bootstrap_ci95'])


if __name__ == '__main__': unittest.main()
