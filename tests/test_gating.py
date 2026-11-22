import copy
import json
import unittest
from conformation_grounding.gating import (DIRECTORY, centroid_distance, direction, execute_gate_tool,
                                          payload_of, solve_prompt, verified_lock)
from conformation_grounding.gating_evaluate import score, aggregate
from conformation_grounding.io import ROOT, load, read_jsonl


class GateTests(unittest.TestCase):
    def test_centroid_is_not_average_pair_distance(self):
        coords = {'a':[0,0,0], 'b':[2,0,0], 'c':[1,3,0]}
        self.assertEqual(centroid_distance(coords, [['a','b'],['c']]), 3)
        self.assertIsNone(centroid_distance(coords, [['a'],['missing']]))
        with self.assertRaises(ValueError):
            centroid_distance(coords, [['a','a'],['c']])
        with self.assertRaises(ValueError):
            centroid_distance(coords, [['a'],['a']])

    def test_boundaries_and_numeric_failure_denominator(self):
        self.assertEqual(direction(.5), 'stable')
        self.assertEqual(direction(-.5), 'stable')
        self.assertEqual(direction(.50001), 'increased')
        target = next(r for r in read_jsonl(DIRECTORY/'targets_private.jsonl') if r['variant']=='coordinates')
        bad = score(target, {'prediction': {'distance_angstrom': True}, 'error': None})
        self.assertFalse(bad['numeric_correct'])
        failed = score(target, None)
        self.assertTrue(failed['technical_failure'])
        self.assertEqual(aggregate([failed])['numeric_accuracy_macro_family'], 0)

    def test_locked_dev_members_and_expected_exclusions(self):
        verified_lock(DIRECTORY, 'dataset.lock.json')
        split = {(r['dataset_root']+':'+r['pair_id']):r['split'] for r in read_jsonl(ROOT/'splits/family_holdout_v2/split_manifest.jsonl')}
        for row in read_jsonl(DIRECTORY/'truths_private.jsonl'):
            self.assertEqual(split[row['pair_id']], 'development')
            self.assertLess(row['independent_error_max_angstrom'], 1e-6)
        audit = read_jsonl(DIRECTORY/'source_audit.jsonl')
        self.assertEqual({r['definition']['id'] for r in audit if r['status']=='excluded'},
                         {'potf_distal_gate','potf_distal_patch'})
        self.assertFalse(load(ROOT/'experiments/holdout_candidate_v2/request_set.lock.json')['evaluation_authorized'])

    def test_prompts_truth_and_invariance(self):
        requests = read_jsonl(DIRECTORY/'requests.jsonl')
        targets = {r['request_id']:r for r in read_jsonl(DIRECTORY/'targets_private.jsonl')}
        sequence = {}
        for row in requests:
            p = payload_of(row['prompt'])
            for hidden in ('pair_id','pdb_id','protein','tier','source','distance_A_angstrom','distance_B_angstrom'):
                self.assertNotIn(hidden, p)
            prediction = solve_prompt(row['prompt'])
            result = score(targets[row['request_id']], {'prediction':prediction,'error':None})
            self.assertTrue(result['protocol_correct'], row['request_id'])
            if row['variant']=='sequence_only':
                if row['question_id'] in sequence:
                    self.assertEqual(sequence[row['question_id']], row['prompt'])
                sequence[row['question_id']] = row['prompt']

    def test_tools_cannot_query_other_groups(self):
        row = next(r for r in read_jsonl(DIRECTORY/'requests.jsonl') if r['variant']=='coordinates')
        p = payload_of(row['prompt'])
        answer = execute_gate_tool(p, 'measure_group_distance', {'groups':p['groups']})
        self.assertAlmostEqual(answer['distance_angstrom'], solve_prompt(row['prompt'])['distance_angstrom'])
        with self.assertRaises(ValueError):
            execute_gate_tool(p, 'read_file', {'path':'targets_private.jsonl'})
        with self.assertRaises(ValueError):
            execute_gate_tool(p, 'measure_group_distance', {'groups':[['unseen'],['other'] ]})


if __name__ == '__main__': unittest.main()
