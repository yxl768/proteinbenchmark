import copy
import unittest
from conformation_grounding.baselines import solve, constant
from conformation_grounding.paper_protocol import admission, make_contact_requests
from conformation_grounding.paper_run import select_requests
from conformation_grounding.paper_evaluate import (summarize, unscored, render_report,
    group_statistics, score_case, auxiliary_report, consistency_report)
from conformation_grounding.prompts import parse_payload


class PaperProtocolTests(unittest.TestCase):
    def setUp(self):
        self.pair = {'sequence': 'AAAAAAAA', 'sequence_group_id': 'seq'}
        self.norm = {'sequence': 'AAAAAAAA', 'positions': list(range(1, 9))}
        for state, d in [('A', 2.), ('B', 10.)]:
            self.norm['coordinates_' + state] = {str(p): [float(p), 1., 0.] for p in range(1, 9)}
            self.norm['coordinates_' + state].update({'1': [0., 0., 0.], '7': [d, 0., 0.]})
        self.q = {'question_id': 'q', 'positions': [1, 7], 'distances': {'A': 2., 'B': 10.},
                  'contact_A': True, 'contact_B': False, 'change': 'lost', 'atom_witnesses': {}}
        for state in ('A', 'B'):
            self.q['atom_witnesses'][state] = [{'position': p, 'primary_xyz': self.norm['coordinates_' + state][str(p)]} for p in [1, 7]]
        self.route = {'question_id': 'q', 'pair_id': 'p', 'tier': 'intrachain_CA_contact',
                      'homology_component_id': 'h', 'dependency_group_id': 'd', 'pool': 'main_development'}
        self.requests, self.targets = make_contact_requests(self.pair, self.q, self.norm, self.route)

    def responses(self, requests=None):
        return [{'request_id': r['request_id'], 'prompt_sha256': r['prompt_sha256'],
                 'prediction': solve(r['prompt']), 'error': None} for r in (requests or self.requests)]

    def subset(self, condition):
        rs = [r for r in self.requests if r['condition'] == condition]
        return [r for r in self.targets if r['condition'] == condition], self.responses(rs)

    def test_all_deterministic_conditions_pass_without_targets(self):
        for condition in {r['condition'] for r in self.requests}:
            ts, rs = self.subset(condition); diagnostic = condition in {'sequence_only', 'missing_atom'}
            result = summarize(ts, rs, True, diagnostic)
            self.assertEqual(result['refusal_protocol_accuracy' if diagnostic else 'accuracy'], 1., condition)

    def test_sequence_identical_and_no_truth_leak(self):
        rows = [r for r in self.requests if r['condition'] == 'sequence_only']
        self.assertEqual(rows[0]['prompt'], rows[1]['prompt'])
        for r in self.requests:
            payload = parse_payload(r['prompt'])
            for key in ('change', 'answer', 'pair_id'): self.assertNotIn(key, payload)
            if r['condition'] != 'facts': self.assertNotIn('distance_fact', payload)

    def test_normalized_atom_tampering_rejected(self):
        bad = copy.deepcopy(self.norm); bad['coordinates_A']['1'][0] = 1.
        with self.assertRaises(ValueError): make_contact_requests(self.pair, self.q, bad, self.route)

    def test_no_truth_and_no_attempts_are_null(self):
        self.assertIsNone(unscored('not_evaluated', 'NO_VALIDATED_GROUND_TRUTH')['accuracy'])
        ts, _ = self.subset('coordinates'); result = summarize(ts, [], False)
        self.assertEqual(result['status'], 'not_run'); self.assertIsNone(result['accuracy'])

    def test_real_zero_is_preserved_in_json_and_display(self):
        ts, rs = self.subset('coordinates'); requests = {r['request_id']: r for r in self.requests}
        for row in rs: row['prediction'] = constant(requests[row['request_id']]['prompt'], False)
        result = summarize(ts, rs, True)
        self.assertEqual(result['accuracy'], 0.)
        text = render_report({'results': {'wrong': result, 'pocket': unscored('not_evaluated', 'NO_VALIDATED_GROUND_TRUTH')}})
        self.assertIn('0.00%', text); self.assertIn('未评估 | —', text)

    def test_partial_outputs_keep_denominator_without_inventing_failures(self):
        ts, rs = self.subset('coordinates'); result = summarize(ts, rs[:1], False)
        self.assertEqual(result['status'], 'incomplete'); self.assertIsNone(result['accuracy'])
        self.assertEqual((result['scheduled_requests'], result['missing_attempt_records'], result['technical_failure_count']), (2, 1, 0))
        with self.assertRaises(ValueError): summarize(ts, rs[:1], True)

    def test_technical_errors_count_as_incorrect(self):
        ts, rs = self.subset('coordinates')
        for row in rs: row.update(prediction=None, error={'type': 'Timeout'})
        result = summarize(ts, rs, True)
        self.assertEqual((result['accuracy'], result['technical_failure_rate']), (0., 1.))

    def test_correct_refusal_is_separate_from_geometry_accuracy(self):
        ts, rs = self.subset('missing_atom'); result = summarize(ts, rs, True, True)
        self.assertEqual(result['refusal_protocol_accuracy'], 1.)
        self.assertIsNone(result['accuracy']); self.assertFalse(result['eligible_for_primary_result_table'])

    def test_duplicate_unknown_and_stale_prompt_rejected(self):
        ts, rs = self.subset('coordinates')
        with self.assertRaises(ValueError): summarize(ts, rs + rs[:1], True)
        for key in ('request_id', 'prompt_sha256'):
            bad = copy.deepcopy(rs); bad[0][key] = 'unexpected'
            with self.assertRaises(ValueError): summarize(ts, bad, True)

    def test_AI_does_not_override_scientific_quarantine(self):
        r = {'quality_qualified': True, 'recommended_partition': 'quarantine_unknown_domain',
             'task': 'contact', 'pair_has_changed_and_stable_in_task': True}
        self.assertEqual(admission(r)[0], 'quarantine')
        r['recommended_partition'] = 'heldout_candidate_not_authorized'
        self.assertEqual(admission(r)[0], 'main_heldout')
        r['pair_has_changed_and_stable_in_task'] = False
        self.assertEqual(admission(r)[0], 'quarantine')

    def test_whole_A_B_selection_and_no_holdout_tuning_subset(self):
        rows = select_requests(self.requests, 'main_development', ['coordinates'], 1)
        self.assertEqual({r['state'] for r in rows}, {'A', 'B'})
        with self.assertRaises(ValueError): select_requests(self.requests, 'main_heldout', ['coordinates'], 1)
        with self.assertRaises(ValueError): select_requests(rows[:1], 'main_development', ['coordinates'])

    def test_nonfinite_and_boolean_confidence_are_technical_failures(self):
        ts, rs = self.subset('coordinates')
        for value in [float('nan'), float('inf'), True]:
            bad = copy.deepcopy(rs); bad[0]['prediction']['confidence'] = value
            result = summarize(ts, bad, True)
            self.assertEqual(result['accuracy'], 0.); self.assertGreater(result['technical_failure_count'], 0)

    def test_one_dependency_block_does_not_get_false_zero_width_CI(self):
        rows = [{'pair_id': 'a', 'homology_component_id': 'h1', 'dependency_group_id': 'd', 'correct': True},
                {'pair_id': 'b', 'homology_component_id': 'h2', 'dependency_group_id': 'd', 'correct': False}]
        result = group_statistics(rows)
        self.assertEqual(result['statistical_blocks'], 1); self.assertIsNone(result['ci95'])

    def test_heavy_interface_uses_4_5_angstrom(self):
        case = {'task': 'interface', 'metric': 'heavy', 'label': 'gained', 'distances_angstrom': {'A': 5., 'B': 4.}}
        pred = {'abstain': False, 'confidence': 1., 'change': 'gained',
                'evidence': {'distance_A_angstrom': 5., 'distance_B_angstrom': 4.}}
        self.assertTrue(score_case(pred, case)['correct'])

    def test_no_cases_and_unsupported_input_not_model_zero(self):
        self.assertEqual(auxiliary_report([], [])['status'], 'not_evaluated')
        self.assertIsNone(auxiliary_report([], [])['accuracy'])
        self.assertEqual(auxiliary_report([], [], input_supported=False)['status'], 'not_evaluated')
        with self.assertRaises(ValueError): auxiliary_report([], [{'question_id': 'x'}], input_supported=False)

    def test_actual_invariance_and_structure_replacement_consistency(self):
        results = consistency_report(self.targets, self.responses(), True)
        for condition, result in results.items(): self.assertEqual(result['answer_consistency'], 1., condition)
        result = consistency_report([r for r in self.targets if r['condition'] == 'se3'], [], False)
        self.assertIsNone(result['se3']['answer_consistency'])


if __name__ == '__main__': unittest.main()
