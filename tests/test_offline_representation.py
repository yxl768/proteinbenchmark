import unittest

import numpy as np

from evaluation.offline_representation import (block_means, conservative_blocks, pair_values,
                                              shuffled_labels, training_weights)


class OfflineRepresentationTests(unittest.TestCase):
    def test_groups_join_transitively_across_identity_types(self):
        rows = [dict(pair_id='a', homology_component_id='h1', dependency_group_id='d1', sequence_group_ids=['s1']),
                dict(pair_id='b', homology_component_id='h1', dependency_group_id='d2', sequence_group_ids=['s2']),
                dict(pair_id='c', homology_component_id='h3', dependency_group_id='d2', sequence_group_ids=['s3']),
                dict(pair_id='d', homology_component_id='h4', dependency_group_id='d4', sequence_group_ids=['s4'])]
        groups = conservative_blocks(rows)
        self.assertEqual(groups['a'], groups['c'])
        self.assertNotEqual(groups['a'], groups['d'])
        self.assertEqual(groups, conservative_blocks(list(reversed(rows))))

    def test_weighting_gives_equal_blocks_and_pairs(self):
        rows = [{'pair_id': p, 'block_id': b} for p, b in [('a', 'x'), ('a', 'x'), ('b', 'x'), ('c', 'y')]]
        np.testing.assert_allclose(training_weights(rows), [.125, .125, .25, .5])

    def test_macro_averages_pairs_before_blocks(self):
        rows = [{'pair_id': 'a', 'block_id': 'x', 'correct': 1, 'change': 'gained'}]*10
        rows += [{'pair_id': 'b', 'block_id': 'x', 'correct': 0, 'change': 'lost'}]
        self.assertEqual(block_means(rows), {'x': .5})

    def test_pair_requires_both_states_and_consistent_groups(self):
        a = dict(question_id='q', pair_id='p', block_id='b', change='gained', state='A', target=0)
        b = dict(a, state='B', target=1)
        self.assertEqual(pair_values([a, b], [0, 0])[0]['correct'], 0)
        self.assertEqual(pair_values([a, b], [0, 1])[0]['correct'], 1)
        with self.assertRaises(ValueError):
            pair_values([a], [0])
        with self.assertRaises(ValueError):
            pair_values([a, dict(b, block_id='other')], [0, 1])

    def test_label_shuffle_stays_inside_training_blocks(self):
        rows = [{'block_id': 'a'}]*5 + [{'block_id': 'b'}]*5
        labels = np.array([0, 0, 0, 1, 1, 0, 1, 1, 1, 1])
        original = labels.copy()
        result = shuffled_labels(rows, labels, 7)
        self.assertEqual(result[:5].sum(), 2)
        self.assertEqual(result[5:].sum(), 4)
        np.testing.assert_array_equal(labels, original)
        np.testing.assert_array_equal(result, shuffled_labels(rows, labels, 7))


if __name__ == '__main__':
    unittest.main()
