import unittest
from answer_disposition import combine_units, disposition, summarize, truth_refusal, sequence_dispositions


def contact(state='A', abstain=False, technical=False):
    return dict(model='model', scorer='contact', request=dict(request_id=state, question_id='q',
        condition='coordinates', state=state, expected_abstain=False),
        response=dict(prediction=dict(abstain=abstain)),
        score=dict(technical_failure=technical, correct=not (abstain or technical),
                   evidence_correct=not (abstain or technical)))


class DispositionTests(unittest.TestCase):
    def test_only_complete_verified_sequence_route_is_included(self):
        summary=dict(completed_response_records=1, distance=[dict(model='done', complete=True, scheduler_verified=True),
            dict(model='pending', complete=False, scheduler_verified=False)])
        score=dict(technical_failure=False, explicit_abstention=True, strict_refusal_correct=True,
            schema_valid=True, execution_error=None)
        rows=[dict(model=model,dataset='sequence_distance', request_id=model,question_id='q',group='g',score=score)
              for model in ('done','pending')]
        result=sequence_dispositions(summary,rows)
        self.assertEqual(len(result),1)
        self.assertEqual(result[0]['status'],'abstention')
        self.assertTrue(result[0]['correct_abstention'])
        self.assertEqual(result[0]['evidence_regime'],'insufficient_evidence')

    def test_sequence_disposition_cannot_drop_completed_responses(self):
        with self.assertRaises(AssertionError):
            sequence_dispositions(dict(completed_response_records=1,distance=[]),[])
    def test_one_state_refusal_removes_pair_from_answered_coverage(self):
        rows=[disposition('contact', contact('A')), disposition('contact', contact('B', abstain=True))]
        units=combine_units(rows)
        self.assertEqual(units[0]['status'], 'abstention')
        result=summarize(units, 'paired_question')
        self.assertEqual(result['denominator'], 1)
        self.assertEqual(result['answer_coverage'], 0)
        self.assertIsNone(result['answered_complete_accuracy'])

    def test_technical_failure_takes_precedence_over_refusal(self):
        rows=[disposition('contact', contact('A', technical=True)),
              disposition('contact', contact('B', abstain=True))]
        self.assertEqual(combine_units(rows)[0]['status'], 'technical_failure')
        malformed=disposition('contact', contact(abstain=True, technical=True))
        self.assertTrue(malformed['invalid_format_refusal_signal'])
        self.assertEqual(malformed['status'], 'technical_failure')

    def test_partial_evidence_refusal_still_requires_visible_measurements(self):
        row=dict(model='model', scorer='bsa', request=dict(request_id='x',question_id='q',condition='missing_B',
            target=dict(answer='insufficient',area_A=100,area_B=None,delta_B_minus_A=None)),
            response={}, score=dict(parsed=dict(answer='insufficient',area_A=None,area_B=None),
                                    schema_valid=True,answer_correct=True,complete_correct=False))
        record=disposition('bsa',row)
        self.assertEqual(record['status'],'abstention')
        self.assertEqual(record['evidence_regime'],'insufficient_evidence')
        self.assertFalse(record['correct_abstention'])

    def test_abstention_letter_tracks_each_option_order(self):
        row=dict(model='model',scorer='visual_choice',request=dict(request_id='x',question_id='q',condition='S',
            options={'A':dict(abstain=True),'B':dict(abstain=False)}),target=dict(abstain=True),
            response=dict(raw_response='A'),score=dict(free_valid=True,free_correct=True))
        self.assertEqual(disposition('visual_choice',row)['status'],'abstention')
        row['request']['options']={'A':dict(abstain=False),'B':dict(abstain=True)}
        self.assertEqual(disposition('visual_choice',row)['status'],'valid_answer')

    def test_both_contact_states_are_required(self):
        left=disposition('contact',contact('A'));right=dict(left,request_id='duplicate')
        with self.assertRaises(AssertionError):combine_units([left,right])

    def test_mixed_truth_strata_do_not_merge(self):
        left=disposition('contact',contact('A'));right=disposition('contact',contact('B'))
        right['evidence_regime']='insufficient_evidence'
        with self.assertRaises(AssertionError):combine_units([left,right])


if __name__=='__main__':unittest.main()
