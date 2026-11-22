import unittest
import numpy as np
from evaluation.heldout_representations_20261106 import support_mask, validate_routing, pair_key
from evaluation.offline_representation import pair_values
from evaluation.score_heldout_representations_20261106 import summarize_pairs


class HeldoutRepresentationTests(unittest.TestCase):
    def test_homology_leak_rejected_even_when_question_and_pair_differ(self):
        train = [dict(question_id='q1', pair_id='p1', homology_component_id='h1', dependency_group_id='d1')]
        test = [dict(question_id='q2', pair_id='p2', homology_component_id='h1', dependency_group_id='d2')]
        with self.assertRaises(ValueError):
            validate_routing(train, test)
        test[0]['homology_component_id'] = 'h2'
        self.assertFalse(any(validate_routing(train, test).values()))

    def test_missing_backbone_in_one_state_excludes_both_states_only_for_affected_query(self):
        arrays = {s: np.zeros((4, 3, 3)) for s in ('A', 'B')}
        arrays['B'][0, 0, 0] = np.nan
        rows = [{'state': s, 'positions': p} for p in ([1, 2], [3, 4]) for s in ('A', 'B')]
        np.testing.assert_array_equal(support_mask(arrays, rows), [False, False, True, True])

    def test_pair_cache_identity_includes_dataset(self):
        self.assertNotEqual(pair_key('.::pair_0001'), pair_key('datasets/expanded_v2::pair_0001'))

    def test_unsupported_prediction_stays_in_denominator(self):
        rows = []
        for qid, labels in [('changed', [0, 1]), ('stable', [1, 1])]:
            for state, target in zip(('A', 'B'), labels):
                rows.append(dict(question_id=qid, pair_id=qid, block_id=qid,
                                 homology_component_id=qid, dependency_group_id=qid,
                                 state=state, target=target, change='gained' if qid == 'changed' else 'retained'))
        result = summarize_pairs(pair_values(rows, [-1, -1, 1, 1]))
        self.assertEqual(result['all']['questions'], 2)
        self.assertEqual(result['all']['mean'], .5)
        self.assertEqual(result['changed']['mean'], 0.)
        self.assertEqual(result['stable']['mean'], 1.)

    def test_groups_and_pairs_have_equal_weight_despite_question_imbalance(self):
        pairs = []
        for pid, block, n, correct in [('p1', 'g1', 9, 1.), ('p2', 'g1', 1, 0.), ('p3', 'g2', 1, 0.)]:
            pairs.extend(dict(question_id=f'{pid}_{i}', pair_id=pid, block_id=block,
                              homology_component_id=block, dependency_group_id=pid,
                              change='gained', correct=correct) for i in range(n))
        result = summarize_pairs(pairs)
        self.assertEqual(result['all']['mean'], .25)
        self.assertAlmostEqual(result['all']['micro'], 9/11)
        self.assertIsNone(result['stable']['mean'])


if __name__ == '__main__':
    unittest.main()
